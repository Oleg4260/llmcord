import asyncio
from base64 import b64encode
from dataclasses import dataclass, field
import datetime as dt
from zoneinfo import ZoneInfo
import logging
import os
from typing import Any, Literal, Optional
import discord
from discord.app_commands import Choice
from discord.ext import commands
from dotenv import load_dotenv
import httpx
from openai import AsyncOpenAI
import yaml
from splitting import split_message
from wiki import Wiki

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)

MAX_MESSAGE_NODES = 1000
MAX_DISCORD_MESSAGE_LENGTH = 2000

# Message types to include from channel history (skips joins, pins, etc.)
HISTORY_MESSAGE_TYPES = (discord.MessageType.default, discord.MessageType.reply, discord.MessageType.chat_input_command, discord.MessageType.context_menu_command)

# Retries are only used for free models, which often hit rate limits
FREE_MODEL_RETRIES = 10
RETRYABLE_ERRORS = ("429", "Internal Server Error", "Empty response from API")
RETRY_BASE_DELAY = 2 # Seconds, doubles after each retry
RETRY_MAX_DELAY = 10

HISTORY_END_NOTE = "Channel history ends here. Current conversation (reply chain) starts from the next message. Do not refer to any previous topics unless the user does. Revert behaviour to defaults defined in the system prompt."
HISTORY_START_NOTE = "Channel history starts here. Below are the latest messages in the channel. Ignore them unless the user directly refers to them."

def resolve_env(node: Any) -> Any:
    # "<setting>_env: VARIABLE" reads the setting from an environment variable
    if isinstance(node, dict):
        return {key.removesuffix("_env"): os.environ.get(value) if key.endswith("_env") else resolve_env(value) for key, value in node.items()}
    return node

def get_config(filename: str = "config.yaml") -> dict[str, Any]:
    with open(filename, encoding="utf-8") as file:
        return resolve_env(yaml.safe_load(file))

config = get_config()
curr_model = next(iter(config["models"]))

httpx_client = httpx.AsyncClient()
openai_clients: dict[tuple[str, str], AsyncOpenAI] = {}
msg_nodes = {}
history_settings = {} # user_id -> history enabled
wiki = Wiki()

intents = discord.Intents.default()
intents.message_content = True
intents.members = True
intents.presences = True
activity = discord.CustomActivity(name=(config.get("status_message") or "github.com/Oleg4260/llmcord")[:128])
discord_bot = commands.Bot(intents=intents, activity=activity, command_prefix=None)


@dataclass
class MsgNode:
    text: Optional[str] = None
    images: list[dict[str, Any]] = field(default_factory=list) # Downloaded so far, in image_attachments order
    image_attachments: list[discord.Attachment] = field(default_factory=list)

    role: Literal["user", "assistant"] = "assistant"
    user_id: Optional[int] = None

    parent_msg: Optional[discord.Message] = None
    parent_resolved: bool = False

    edited_msg: Optional[discord.Message] = None # Newest version, if edited after it was cached

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def message_prefix(time: dt.datetime, user: discord.abc.User) -> str:
    return f"{time.strftime('%d.%m.%Y %H:%M')} {user.name}: "


# Permissions

def is_allowed(msg: discord.Message, config: dict[str, Any], is_dm: bool) -> bool:
    permissions = config["permissions"]
    user_is_admin = msg.author.id in permissions["users"]["admin_ids"]

    role_ids = {role.id for role in getattr(msg.author, "roles", ())}
    channel_ids = set(filter(None, (msg.channel.id, getattr(msg.channel, "parent_id", None), getattr(msg.channel, "category_id", None))))

    (allowed_user_ids, blocked_user_ids), (allowed_role_ids, blocked_role_ids), (allowed_channel_ids, blocked_channel_ids) = (
        (perm["allowed_ids"], perm["blocked_ids"]) for perm in (permissions["users"], permissions["roles"], permissions["channels"])
    )

    allow_all_users = not allowed_user_ids if is_dm else not allowed_user_ids and not allowed_role_ids
    is_good_user = user_is_admin or allow_all_users or msg.author.id in allowed_user_ids or any(id in allowed_role_ids for id in role_ids)
    is_bad_user = not is_good_user or msg.author.id in blocked_user_ids or any(id in blocked_role_ids for id in role_ids)

    if is_dm:
        is_good_channel = user_is_admin or config.get("allow_dms", True)
    else:
        is_good_channel = not allowed_channel_ids or any(id in allowed_channel_ids for id in channel_ids)
    is_bad_channel = not is_good_channel or any(id in blocked_channel_ids for id in channel_ids)

    return not is_bad_user and not is_bad_channel


# LLM

def get_openai_client(base_url: str, api_key: str) -> AsyncOpenAI:
    # Reuse clients so connections stay open between replies
    if (base_url, api_key) not in openai_clients:
        openai_clients[base_url, api_key] = AsyncOpenAI(base_url=base_url, api_key=api_key)
    return openai_clients[base_url, api_key]

def get_llm(config: dict[str, Any], model_name: str) -> tuple[AsyncOpenAI, dict[str, Any], bool]:
    # Returns the client, request parameters and whether the model supports images
    provider, model = model_name.split("/", 1)
    provider_config = config["providers"][provider]
    model_parameters = dict(config["models"].get(model_name) or {})
    supports_images = bool(model_parameters.pop("images", False)) # Our own setting, not sent to the API

    client = get_openai_client(provider_config["base_url"], provider_config.get("api_key", "sk-no-key-required"))
    request = dict(
        model=model,
        stream=True,
        extra_headers=provider_config.get("extra_headers"),
        extra_query=provider_config.get("extra_query"),
        extra_body=(provider_config.get("extra_body") or {}) | model_parameters or None,
    )
    return client, request, supports_images

# Conversation

class Conversation:
    """Reply chain of a message, plus channel history if enabled. In threads, nothing outside the thread is loaded except the chain the thread was started from."""

    def __init__(self, new_msg: discord.Message, config: dict[str, Any], history_enabled: bool, supports_images: bool):
        self.new_msg = new_msg
        self.channel = new_msg.channel
        self.is_dm = self.channel.type == discord.ChannelType.private
        self.in_thread = isinstance(self.channel, discord.Thread)
        self.history_enabled = history_enabled

        self.timezone = ZoneInfo(config["timezone"])
        self.max_text = config.get("max_text", 100000)
        self.max_messages = config.get("max_messages", 25)
        self.images_left = config.get("max_images", 5) if supports_images else 0 # Shared by the whole conversation

        self.messages: list[dict[str, Any]] = [] # Newest first, reversed in build()
        self.included_ids: set[int] = set()
        self._recent_msgs: Optional[list[discord.Message]] = None

    async def build(self) -> list[dict[str, Any]]:
        # Bot message prefix, so the model doesn't write it itself or think the bot is a human user
        self.messages.append(dict(role="assistant", content=message_prefix(dt.datetime.now(self.timezone), discord_bot.user)))

        oldest_chain_msg = await self._add_reply_chain()

        if self.history_enabled and len(self.messages) < self.max_messages:
            try:
                await self._add_history(above=oldest_chain_msg)
            except Exception as e:
                logging.exception(f"Error fetching channel history: {e}")

        return self.messages[::-1]

    async def _add_reply_chain(self) -> discord.Message:
        # Returns the oldest message of the chain
        curr_msg = oldest_msg = self.new_msg
        while curr_msg is not None and len(self.messages) < self.max_messages:
            await self._add_message(curr_msg)
            oldest_msg = curr_msg
            curr_msg = await self._get_parent(curr_msg)
        return oldest_msg

    async def _add_history(self, above: discord.Message) -> None:
        limit = self.max_messages - len(self.messages)
        recent = await self._get_recent_msgs()
        recent_ids = [m.id for m in recent]

        if above.id == self.new_msg.id:
            start = 0
        elif above.id in recent_ids:
            start = recent_ids.index(above.id) + 1
        else:
            start = None

        if start is not None:
            history = recent[start:start + limit]
            # Got fewer than requested = reached the start of the channel
            need_more = len(history) < limit and len(recent) == self.max_messages
        else:
            history = []
            need_more = True

        if need_more: # Chain goes further back than the fetched messages
            before = history[-1] if history else above
            history += [m async for m in self.channel.history(before=before, limit=limit - len(history))]

        self.messages.append(dict(role="system", content=HISTORY_END_NOTE))
        for msg in history:
            if msg.type in HISTORY_MESSAGE_TYPES:
                await self._add_message(msg)

        # Reached the top of a thread: add the reply chain it was started from
        room_left = limit - len(history)
        if room_left > 0:
            curr_msg = await self._get_thread_starter()
            while curr_msg is not None and curr_msg.id not in self.included_ids and room_left > 0:
                await self._add_message(curr_msg)
                room_left -= 1
                curr_msg = await self._get_parent(curr_msg)

        self.messages.append(dict(role="system", content=HISTORY_START_NOTE))

    async def _add_message(self, msg: discord.Message) -> None:
        if message := await self._format_message(msg):
            self.messages.append(message)
        self.included_ids.add(msg.id)

    async def _format_message(self, msg: discord.Message) -> Optional[dict[str, Any]]:
        node = msg_nodes.setdefault(msg.id, MsgNode())

        async with node.lock:
            if node.text is None:
                await self._load_node(node.edited_msg or msg, node)

            # Download only the images that still fit in the budget
            missing = node.image_attachments[len(node.images):self.images_left]
            if missing:
                responses = await asyncio.gather(*[httpx_client.get(att.url) for att in missing], return_exceptions=True)
                for att, resp in zip(missing, responses):
                    if isinstance(resp, httpx.Response) and resp.is_success:
                        node.images.append(dict(type="image_url", image_url=dict(url=f"data:{att.content_type};base64,{b64encode(resp.content).decode('utf-8')}")))
                    else:
                        logging.warning(f"Could not download image {att.filename}: {resp}")
                        node.image_attachments.remove(att) # Don't try again

            images = node.images[:self.images_left]
            self.images_left -= len(images)

            if images:
                content = ([dict(type="text", text=node.text[:self.max_text])] if node.text else []) + images
            else:
                content = node.text[:self.max_text] if node.text else ""

            return dict(content=content, role=node.role) if content else None

    async def _load_node(self, msg: discord.Message, node: MsgNode) -> None:
        msg_date_local = msg.created_at.replace(tzinfo=dt.timezone.utc).astimezone(self.timezone)
        cleaned_content = msg.content.removeprefix(discord_bot.user.mention).lstrip() if self.is_dm else msg.content # Remove bot mention if in DM
        formatted_message = message_prefix(msg_date_local, msg.author) + cleaned_content

        text_attachments = [att for att in msg.attachments if att.content_type and att.content_type.startswith("text")]
        text_contents = await asyncio.gather(*[self._download_text(att) for att in text_attachments])

        # Images are downloaded later in _format_message()
        node.image_attachments = [att for att in msg.attachments if att.content_type and att.content_type.startswith("image")]

        node.text = "\n".join(
            ([formatted_message] if msg.content != discord_bot.user.mention else [])
            + ["\n".join(filter(None, (embed.title, embed.description, getattr(embed.footer, 'text', None)))) for embed in msg.embeds]
            + [component.content for component in msg.components if getattr(component, "type", None) == discord.ComponentType.text_display]
            + [f"[{att.filename}]" for att in msg.attachments]
            + [text for text in text_contents if text]
        )

        node.role = "assistant" if msg.author == discord_bot.user else "user"
        node.user_id = msg.author.id if node.role == "user" else None

    async def _download_text(self, att: discord.Attachment) -> Optional[str]:
        # Only the first max_text characters are used, so big files are only partly downloaded
        max_bytes = self.max_text * 4 # UTF-8 characters are up to 4 bytes
        try:
            async with httpx_client.stream("GET", att.url) as resp:
                resp.raise_for_status()
                data = bytearray()
                async for chunk in resp.aiter_bytes():
                    data += chunk
                    if len(data) >= max_bytes:
                        break
                return data[:max_bytes].decode(resp.encoding or "utf-8", errors="replace")
        except Exception as e:
            logging.warning(f"Could not download attachment {att.filename}: {e!r}")
            return None

    async def _get_parent(self, msg: discord.Message) -> Optional[discord.Message]:
        node = msg_nodes.setdefault(msg.id, MsgNode())
        async with node.lock:
            if not node.parent_resolved:
                try:
                    node.parent_msg = await self._find_parent(node.edited_msg or msg)
                except discord.HTTPException as e:
                    logging.warning(f"Could not fetch parent of message {msg.id}: {e}")
                node.parent_resolved = True
        return node.parent_msg

    async def _find_parent(self, msg: discord.Message) -> Optional[discord.Message]:
        # The replied message, or the previous message if this one continues it
        ref = msg.reference
        if ref is not None:
            # Only replies in the same channel (not forwards or thread starter links)
            if ref.type == discord.MessageReferenceType.default and ref.channel_id == msg.channel.id:
                return await self._get_replied_msg(msg)
            return None

        if discord_bot.user.mention not in (msg.content or ""):
            prev_msg = await self._get_prev_msg(msg)
            if (
                prev_msg
                and prev_msg.type in (discord.MessageType.default, discord.MessageType.reply)
                and prev_msg.author == (discord_bot.user if self.is_dm else msg.author)
            ):
                return prev_msg
        return None

    async def _get_recent_msgs(self) -> list[discord.Message]:
        # Fetched once and reused, to avoid an API call per message
        if self._recent_msgs is None:
            try:
                self._recent_msgs = [m async for m in self.channel.history(before=self.new_msg, limit=self.max_messages)]
            except discord.HTTPException as e:
                logging.warning(f"Could not fetch recent messages: {e}")
                self._recent_msgs = []
        return self._recent_msgs

    async def _get_prev_msg(self, msg: discord.Message) -> Optional[discord.Message]:
        if msg.channel.id == self.channel.id:
            recent = await self._get_recent_msgs()
            for newer, older in zip([self.new_msg] + recent, recent):
                if newer.id == msg.id:
                    return older
            if recent and recent[-1].id == msg.id and len(recent) < self.max_messages:
                return None # Start of the channel
        # Older than the fetched messages, or in the parent channel of a thread
        return ([m async for m in msg.channel.history(before=msg, limit=1)] or [None])[0]

    async def _get_replied_msg(self, msg: discord.Message) -> Optional[discord.Message]:
        ref = msg.reference
        if isinstance(ref.resolved, discord.Message): # Usually included with the reply
            return ref.resolved
        if isinstance(ref.resolved, discord.DeletedReferencedMessage):
            return None
        if ref.cached_message:
            return ref.cached_message
        if msg.channel.id == self.channel.id:
            for m in await self._get_recent_msgs():
                if m.id == ref.message_id:
                    return m
        return await msg.channel.fetch_message(ref.message_id)

    async def _get_thread_starter(self) -> Optional[discord.Message]:
        if not self.in_thread:
            return None
        if self.channel.starter_message:
            return self.channel.starter_message
        try:
            if isinstance(self.channel.parent, discord.TextChannel):
                return await self.channel.parent.fetch_message(self.channel.id)
            return await self.channel.fetch_message(self.channel.id) # Forum post
        except discord.HTTPException:
            return None # Thread has no starter message


# System prompt

def describe_roles(guild: discord.Guild) -> list[str]:
    return [
        str(dict(name=role.name, id=role.id, color=str(role.color), created_at=str(role.created_at), members=len(role.members)))
        for role in guild.roles
        if len(role.members) > 0 and not role.is_bot_managed() and not role.is_default()
    ]

def describe_members(channel: discord.abc.GuildChannel) -> list[str]:
    return [
        str(dict(
            id=member.id,
            username=member.name,
            display_name=member.display_name,
            global_name=member.global_name,
            status=str(member.status),
            activities=[str(activity) for activity in member.activities],
            roles=[role.id for role in member.roles[1:]], # Remove @everyone
            created_at=str(member.created_at),
            joined_at=str(member.joined_at),
        ))
        for member in channel.guild.members
        if channel.permissions_for(member).read_messages and (member == discord_bot.user or not member.bot)
    ]

async def build_system_prompt(new_msg: discord.Message, config: dict[str, Any], history_enabled: bool) -> str:
    with open(config["prompt_file"], encoding="utf-8") as file:
        system_prompt = file.read()

    timezone = ZoneInfo(config["timezone"])
    channel = new_msg.channel
    emojis = [f"<{'a' if e.animated else ''}:{e.name}:{e.id}>" for e in discord_bot.emojis]

    extras = [
        f"Current date and time ({timezone}): {dt.datetime.now(timezone).strftime('%b %-d %Y %H:%M:%S')}",
        f"Current model: {curr_model}",
        f"Custom emojis available: {' '.join(emojis) if emojis else 'None'}",
    ]

    if pages := await wiki.get_pages(config): # Waits if the wiki is loading
        extras.append(f"Wiki pages: {pages}")

    if channel.type == discord.ChannelType.private:
        extras.append(f"You are currently in a DM channel with user {new_msg.author.name}.")
    else:
        if not history_enabled:
            extras.append("Access to channel history is disabled. Only current conversation is visible.")
        if isinstance(channel, discord.Thread):
            parent = channel.parent
            extras.append(f"Server name: {new_msg.guild.name}, Thread name: {channel.name}, in channel: {getattr(parent, 'name', None)}, Channel topic: {getattr(parent, 'topic', None)}")
        else:
            extras.append(f"Server name: {new_msg.guild.name}, Channel name: {channel.name}, Channel topic: {getattr(channel, 'topic', None)}")
        extras.append(f"Roles in the server:{describe_roles(new_msg.guild)}")
        extras.append(f"Users in the channel:{describe_members(channel)}")

    return "\n".join([system_prompt] + extras)

def dump_conversation(messages: list[dict[str, Any]], filename: str = "history.txt") -> None:
    # Dump of the last conversation sent to the LLM (for debug purposes)
    with open(filename, "w", encoding="utf-8") as file:
        for msg in messages:
            file.write(f"[{msg['role']}]: {msg['content']}\n")


# Reply

async def generate_response(new_msg: discord.Message, client: AsyncOpenAI, request: dict[str, Any]) -> list[str]:
    response = ""
    async with new_msg.channel.typing():
        async for chunk in await client.chat.completions.create(**request):
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            response += choice.delta.content or ""
            if choice.finish_reason is not None:
                break
    if not response.strip():
        raise ValueError("Empty response from API")
    return split_message(response, MAX_DISCORD_MESSAGE_LENGTH)

async def send_reply(new_msg: discord.Message, client: AsyncOpenAI, request: dict[str, Any], max_retries: int) -> None:
    status_msg = None # Shows errors/retries, then gets replaced with the reply

    async def show_status(text: str) -> None:
        nonlocal status_msg
        try:
            if status_msg:
                await status_msg.edit(content=text)
            else:
                status_msg = await new_msg.reply(content=text, suppress_embeds=True)
        except discord.HTTPException as e:
            logging.warning(f"Could not show status message: {e}")

    async def msg_deleted() -> bool:
        try:
            await new_msg.channel.fetch_message(new_msg.id)
            return False
        except discord.NotFound:
            if status_msg:
                try:
                    await status_msg.delete()
                except Exception:
                    pass
            return True
        except Exception:
            return False # Ignore temporary network/rate issues

    # Only generation is retried, so a reply is never sent twice
    parts = None
    for attempt in range(max_retries + 1):
        if await msg_deleted():
            return
        try:
            parts = await generate_response(new_msg, client, request)
            break
        except Exception as e:
            if await msg_deleted():
                return
            error = str(e)
            if attempt < max_retries and any(err in error for err in RETRYABLE_ERRORS):
                delay = min(RETRY_BASE_DELAY * 2 ** attempt, RETRY_MAX_DELAY)
                logging.warning(f"API error, retrying {attempt + 1}/{max_retries} in {delay}s: {error}")
                await show_status(f"`{error}`\nRetrying {attempt + 1}/{max_retries}...")
                await asyncio.sleep(delay)
            else:
                logging.exception(f"Error while generating response: {error}")
                await show_status(f"`{error}`")
                return

    if parts is None or await msg_deleted():
        return

    # Nodes stay locked until their text is set, so replies to them wait for it
    locked_nodes = []
    try:
        for i, part in enumerate(parts):
            if i == 0 and status_msg:
                await status_msg.edit(content=part)
                response_msg = status_msg
            else:
                reply_target = response_msg if i > 0 else new_msg
                response_msg = await reply_target.reply(content=part, suppress_embeds=True)

            node = MsgNode(parent_msg=new_msg, parent_resolved=True)
            await node.lock.acquire()
            msg_nodes[response_msg.id] = node
            locked_nodes.append(node)
    except Exception as e:
        logging.exception(f"Error while sending response ({len(locked_nodes)}/{len(parts)} parts sent): {e}")
    finally:
        # Always unlock, otherwise replies to these messages would hang
        sent_text = "\n".join(parts[:len(locked_nodes)])
        for node in locked_nodes:
            node.text = sent_text
            node.lock.release()

async def trim_msg_nodes() -> None:
    # Delete oldest MsgNodes (lowest message IDs) from the cache
    if (num_nodes := len(msg_nodes)) > MAX_MESSAGE_NODES:
        for msg_id in sorted(msg_nodes.keys())[: num_nodes - MAX_MESSAGE_NODES]:
            async with msg_nodes.setdefault(msg_id, MsgNode()).lock:
                msg_nodes.pop(msg_id, None)


# Commands and events

@discord_bot.tree.command(name="history", description="Toggle use of channel history.")
async def history_command(interaction: discord.Interaction) -> None:
    user = interaction.user

    await interaction.response.defer(ephemeral=True)
    config = await asyncio.to_thread(get_config)
    if not config.get("read_history", False):
        await interaction.followup.send("Channel history is disabled in the configuration.", ephemeral=True)
        return

    history_settings[user.id] = not history_settings.get(user.id, True)
    await interaction.followup.send(f"Channel history {'enabled' if history_settings[user.id] else 'disabled'} for user {user.name}.")

@discord_bot.tree.command(name="model", description="View or switch the current model")
async def model_command(interaction: discord.Interaction, model: str) -> None:
    global curr_model
    config = await asyncio.to_thread(get_config)

    if model == curr_model:
        output = f"Current model: `{curr_model}`"
    elif interaction.user.id in config["permissions"]["users"]["admin_ids"]:
        curr_model = model
        output = f"Model switched to: `{model}`"
        logging.info(output)
    else:
        output = "You don't have permission to change the model."

    await interaction.response.send_message(output, ephemeral=(interaction.channel.type == discord.ChannelType.private))

@model_command.autocomplete("model")
async def model_autocomplete(interaction: discord.Interaction, curr_str: str) -> list[Choice[str]]:
    config = await asyncio.to_thread(get_config)

    choices = [Choice(name=f"◉ {curr_model} (current)", value=curr_model)] if curr_str.lower() in curr_model.lower() else []
    choices += [Choice(name=f"○ {model}", value=model) for model in config["models"] if model != curr_model and curr_str.lower() in model.lower()]

    return choices[:25]

@discord_bot.event
async def on_ready() -> None:
    logging.info(f"Logged in as {discord_bot.user}.")
    if await discord_bot.tree.sync():
        logging.info("Commands synced.")

@discord_bot.event
async def on_raw_message_edit(payload: discord.RawMessageUpdateEvent) -> None:
    # Reset the cached message, so it gets reloaded with the new content. The bot only edits its own messages while sending them.
    if payload.message_id in msg_nodes and payload.message.author != discord_bot.user:
        msg_nodes[payload.message_id] = MsgNode(edited_msg=payload.message)

@discord_bot.event
async def on_message(new_msg: discord.Message) -> None:
    config = await asyncio.to_thread(get_config) # Reloaded so changes apply without a restart

    # The wiki's webhook posts when a page changes
    if Wiki.enabled(config) and new_msg.author.id == config.get("webhook_id"):
        logging.info("Webhook message received, refreshing wiki cache")
        wiki.request_refresh(config)

    is_dm = new_msg.channel.type == discord.ChannelType.private
    if (not is_dm and discord_bot.user not in new_msg.mentions) or new_msg.author.bot:
        return
    if not is_allowed(new_msg, config, is_dm):
        return

    model_name = curr_model
    client, request, supports_images = get_llm(config, model_name)
    history_enabled = config.get("read_history", False) and not is_dm and history_settings.get(new_msg.author.id, True)

    conversation = await Conversation(new_msg, config, history_enabled, supports_images).build()
    logging.info(f"Message received (username/ID: {new_msg.author.name}/{new_msg.author.id}, attachments: {len(new_msg.attachments)}, conversation length: {len(conversation) - 1}):\n{new_msg.content}")

    system_prompt = await build_system_prompt(new_msg, config, history_enabled)
    messages = [dict(role="system", content=system_prompt)] + conversation
    #dump_conversation(messages)

    max_retries = FREE_MODEL_RETRIES if model_name.endswith(":free") else 0
    await send_reply(new_msg, client, request | dict(messages=messages), max_retries)
    await trim_msg_nodes()


async def main() -> None:
    if Wiki.enabled(config):
        wiki.request_refresh(config) # Loads in the background

    await discord_bot.start(config["bot_token"])

try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass
