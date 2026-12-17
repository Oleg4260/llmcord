import asyncio
from base64 import b64encode
from dataclasses import dataclass, field
import datetime as dt
from zoneinfo import ZoneInfo
import logging
from typing import Any, Literal, Optional
import discord
from discord.app_commands import Choice
from discord.ext import commands
from discord.ui import LayoutView, TextDisplay
import httpx
from openai import AsyncOpenAI
import yaml
import dokuwiki as wiki

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)

VISION_MODEL_TAGS = ("claude", "gemini", "gemma", "gpt-4", "gpt-5", "grok-4", "llama", "llava", "mistral", "o3", "o4", "vision", "vl")

MAX_MESSAGE_NODES = 1000

def get_config(filename: str = "config.yaml") -> dict[str, Any]:
    with open(filename, encoding="utf-8") as file:
        return yaml.safe_load(file)

config = get_config()

bot_token = config["bot_token"]

httpx_client = httpx.AsyncClient()
curr_model = next(iter(config["models"]))

msg_nodes = {}
last_task_time = 0
wiki_pages = []
history_settings = {}

async def fetch_wiki():
    global wiki_pages
    try:
        wiki_pages = await wiki.download_all_pages(config["wiki_url"],config["wiki_token"])
        logging.info(f"Wiki fetched successfully, {len(wiki_pages)} pages loaded.")
    except Exception as e:
        logging.error(f"Could not fetch wiki pages: {e}")

intents = discord.Intents.default()
intents.message_content = True
intents.members = True
intents.presences = True
activity = discord.CustomActivity(name=(config.get("status_message") or "github.com/Oleg4260/llmcord")[:128])
discord_bot = commands.Bot(intents=intents, activity=activity, command_prefix=None)

httpx_client = httpx.AsyncClient()

@dataclass
class MsgNode:
    text: Optional[str] = None
    images: list[dict[str, Any]] = field(default_factory=list) # Downloaded images, matching the start of image_attachments
    image_attachments: list[discord.Attachment] = field(default_factory=list)

    role: Literal["user", "assistant"] = "assistant"
    user_id: Optional[int] = None

    parent_msg: Optional[discord.Message] = None

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

@discord_bot.tree.command(name="history", description="Toggle use of channel history.")
async def history(interaction: discord.Interaction):
    global history_settings
    user = interaction.user

    await interaction.response.defer(ephemeral=True)
    if not config.get("read_history", False):
        await interaction.followup.send("Channel history is disabled in the configuration.", ephemeral=True)
        return

    history_settings[user.id] = not history_settings.get(user.id, True)
    await interaction.followup.send(f"Channel history {'enabled' if history_settings[user.id] else 'disabled'} for user {user.name}.")

@discord_bot.tree.command(name="model", description="View or switch the current model")
async def model_command(interaction: discord.Interaction, model: str) -> None:
    global curr_model

    if model == curr_model:
        output = f"Current model: `{curr_model}`"
    else:
        if user_is_admin := interaction.user.id in config["permissions"]["users"]["admin_ids"]:
            curr_model = model
            output = f"Model switched to: `{model}`"
            logging.info(output)
        else:
            output = "You don't have permission to change the model."

    await interaction.response.send_message(output, ephemeral=(interaction.channel.type == discord.ChannelType.private))

@model_command.autocomplete("model")
async def model_autocomplete(interaction: discord.Interaction, curr_str: str) -> list[Choice[str]]:
    global config

    if curr_str == "":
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
async def on_message(new_msg) -> None:

    global msg_nodes, last_task_time, wiki_pages, history_settings

    config = await asyncio.to_thread(get_config)

    with open(config["prompt_file"], "r") as f:
        system_prompt = f.read()

    if new_msg.author.id == config["webhook_id"] and config.get("use_wiki", False):
        logging.info("Webhook message received, refreshing wiki cache")
        await fetch_wiki()

    is_dm = new_msg.channel.type == discord.ChannelType.private

    if (not is_dm and discord_bot.user not in new_msg.mentions) or new_msg.author.bot:
        return

    role_ids = set(role.id for role in getattr(new_msg.author, "roles", ()))
    channel_ids = set(filter(None, (new_msg.channel.id, getattr(new_msg.channel, "parent_id", None), getattr(new_msg.channel, "category_id", None))))

    allow_dms = config.get("allow_dms", True)
    config = await asyncio.to_thread(get_config)

    permissions = config["permissions"]
    user_is_admin = new_msg.author.id in permissions["users"]["admin_ids"]

    (allowed_user_ids, blocked_user_ids), (allowed_role_ids, blocked_role_ids), (allowed_channel_ids, blocked_channel_ids) = (
        (perm["allowed_ids"], perm["blocked_ids"]) for perm in (permissions["users"], permissions["roles"], permissions["channels"])
    )

    allow_all_users = not allowed_user_ids if is_dm else not allowed_user_ids and not allowed_role_ids
    is_good_user = user_is_admin or allow_all_users or new_msg.author.id in allowed_user_ids or any(id in allowed_role_ids for id in role_ids)
    is_bad_user = not is_good_user or new_msg.author.id in blocked_user_ids or any(id in blocked_role_ids for id in role_ids)

    allow_all_channels = not allowed_channel_ids
    is_good_channel = user_is_admin or allow_dms if is_dm else allow_all_channels or any(id in allowed_channel_ids for id in channel_ids)
    is_bad_channel = not is_good_channel or any(id in blocked_channel_ids for id in channel_ids)

    if is_bad_user or is_bad_channel:
        return

    provider_slash_model = curr_model
    provider, model = provider_slash_model.removesuffix(":vision").split("/", 1)

    provider_config = config["providers"][provider]

    base_url = provider_config["base_url"]
    api_key = provider_config.get("api_key", "sk-no-key-required")
    openai_client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    model_parameters = config["models"].get(provider_slash_model, None)

    extra_headers = provider_config.get("extra_headers")
    extra_query = provider_config.get("extra_query")
    extra_body = (provider_config.get("extra_body") or {}) | (model_parameters or {}) or None

    accept_images = any(x in provider_slash_model.lower() for x in VISION_MODEL_TAGS)

    max_text = config.get("max_text", 100000)
    max_images = config.get("max_images", 5) if accept_images else 0
    max_messages = config.get("max_messages", 25)


    timezone = ZoneInfo(config["timezone"])

    async def make_message_prefix(datetime: dt.datetime, user: discord.User):
        return f"{datetime.strftime('%d.%m.%Y %H:%M')} {user.name}: "

    async def format_message(msg: discord.Message):
        """
        Given a discord.Message, return a tuple:
          (message_dict or None, node)
        message_dict is a dict ready to append to `messages` (role/content/optional name)
        node is the MsgNode object for further introspection (parent_msg, etc)
        This function fills msg_nodes cache and fetches attachments/parent as needed.
        """
        node = msg_nodes.setdefault(msg.id, MsgNode())

        async with node.lock:
            if node.text is None:
                msg_date_local = msg.created_at.replace(tzinfo=dt.timezone.utc).astimezone(timezone)
                cleaned_content = msg.content.removeprefix(discord_bot.user.mention).lstrip() if is_dm else msg.content # Remove bot mention if in DM
                formatted_message = await make_message_prefix(msg_date_local, msg.author) + cleaned_content
                
                text_attachments = [att for att in msg.attachments if att.content_type and att.content_type.startswith("text")]
                text_responses = await asyncio.gather(*[httpx_client.get(att.url) for att in text_attachments])

                # Images are downloaded later, only if they fit in the conversation's image budget
                node.image_attachments = [att for att in msg.attachments if att.content_type and att.content_type.startswith("image")]

                node.text = "\n".join(
                    ([formatted_message] if msg.content != discord_bot.user.mention else [])
                    + ["\n".join(filter(None, (embed.title, embed.description, getattr(embed.footer, 'text', None)))) for embed in msg.embeds]
                    + [component.content for component in msg.components if getattr(component, "type", None) == discord.ComponentType.text_display]
                    + [f"[{att.filename}]" for att in msg.attachments]
                    + [resp.text for resp in text_responses]
                )

                node.role = "assistant" if msg.author == discord_bot.user else "user"
                node.user_id = msg.author.id if node.role == "user" else None

                try:
                    if (
                        msg.reference == None
                        and discord_bot.user.mention not in (msg.content or "")
                        and (prev_msg_in_channel := ([m async for m in msg.channel.history(before=msg, limit=1)] or [None])[0])
                        and prev_msg_in_channel.type in (discord.MessageType.default, discord.MessageType.reply)
                        and prev_msg_in_channel.author == (discord_bot.user if msg.channel.type == discord.ChannelType.private else msg.author)
                    ):
                        node.parent_msg = prev_msg_in_channel
                    else:
                        is_public_thread = msg.channel.type == discord.ChannelType.public_thread
                        parent_is_thread_start = is_public_thread and msg.reference == None and getattr(msg.channel, "parent", None) and msg.channel.parent.type == discord.ChannelType.text

                        parent_msg_id = None
                        if parent_is_thread_start:
                            parent_msg_id = msg.channel.id
                        else:
                            parent_msg_id = getattr(msg.reference, "message_id", None)

                        if parent_msg_id:
                            if parent_is_thread_start:
                                try:
                                    node.parent_msg = msg.channel.starter_message or await msg.channel.parent.fetch_message(parent_msg_id)
                                except discord.NotFound:
                                    logging.warning(f"Thread starter message {parent_msg_id} not found")
                                    node.parent_msg = None
                            else:
                                try:
                                    node.parent_msg = msg.reference.cached_message or await msg.channel.fetch_message(parent_msg_id)
                                except discord.NotFound:
                                    logging.warning(f"Referenced message {parent_msg_id} not found")
                                    node.parent_msg = None
                except (discord.NotFound, discord.HTTPException) as e:
                    logging.exception(f"Error fetching parent message: {e}")

            # Messages are formatted newest to oldest, so a shared budget keeps only the latest max_images images
            nonlocal images_left
            # Download only the images that fit in the remaining budget (kept in the node for later replies)
            missing = node.image_attachments[len(node.images):images_left]
            if missing:
                responses = await asyncio.gather(*[httpx_client.get(att.url) for att in missing], return_exceptions=True)
                for att, resp in zip(missing, responses):
                    if isinstance(resp, httpx.Response) and resp.is_success:
                        node.images.append(dict(type="image_url", image_url=dict(url=f"data:{att.content_type};base64,{b64encode(resp.content).decode('utf-8')}")))
                    else:
                        logging.warning(f"Could not download image {att.filename}: {resp}")
                        node.image_attachments.remove(att) # Don't retry, and keep images matching image_attachments

            images = node.images[:images_left]
            images_left -= len(images)

            if images:
                content = ([dict(type="text", text=node.text[:max_text])] if node.text else []) + images
            else:
                content = node.text[:max_text] if node.text else ""

            if content != "":
                message = dict(content=content, role=node.role)
            else:
                message = None

        return message, node

    # Build message chain
    messages = []
    history_enabled = config.get("read_history", False) and not is_dm and history_settings.get(new_msg.author.id, True)
    curr_msg = new_msg
    oldest_chain_msg = None
    images_left = max_images

    # Add bot message prefix to prevent the model from hallucinating that the bot is a human user or generating the prefix in the reply
    messages.append(dict(role="assistant", content=await make_message_prefix(dt.datetime.now(timezone), discord_bot.user)))

    # Reply chain from newest to oldest
    while curr_msg is not None and len(messages) < max_messages:
        msg_dict, node = await format_message(curr_msg)

        if msg_dict:
            messages.append(msg_dict)

        if node.parent_msg is None:
            oldest_chain_msg = curr_msg

        curr_msg = node.parent_msg

    # Channel history (fetched above the oldest message of reply chain) 
    if history_enabled and len(messages) < max_messages and oldest_chain_msg is not None:
        try:
            channel_history = [m async for m in new_msg.channel.history(before=oldest_chain_msg, limit=(max_messages - len(messages) + 2))] # 2 system messages
            messages.append(dict(role="system", content="Channel history ends here. Current conversation (reply chain) starts from the next message. Do not refer to any previous topics unless the user does. Revert behaviour to defaults defined in the system prompt."))
            for msg in channel_history:
                msg_dict, node = await format_message(msg)
                if msg_dict:
                    messages.append(msg_dict)
            messages.append(dict(role="system", content="Channel history starts here. Below are the latest messages in the channel. Ignore them unless the user directly refers to them."))
        except Exception as e:
            logging.exception(f"Error fetching channel history: {e}")

    logging.info(f"Message received (username/ID: {new_msg.author.name}/{new_msg.author.id}, attachments: {len(new_msg.attachments)}, conversation length: {len(messages)}):\n{new_msg.content}")

    members_list = []
    roles_list = []
    if not is_dm:
        # Get list of roles in the server 
        for role in getattr(new_msg.guild, "roles", []):
            if len(role.members) > 0 and not role.is_bot_managed() and not role.is_default():
                role_info = {
                    "name":role.name,
                    "id":role.id,
                    "color":str(role.color),
                    "created_at":str(role.created_at),
                    "members":len(role.members)
                }
                roles_list.append(f"{role_info}")
        # Get list of users in the channel
        for member in new_msg.guild.members:
            if new_msg.channel.permissions_for(member).read_messages and (member == discord_bot.user or not member.bot):
                member_info = {
                    "id":member.id,
                    "username":member.name,
                    "display_name":member.display_name,
                    "global_name":member.global_name,
                    "status": str(member.status),
                    "activities": [str(activity) for activity in member.activities],
                    "roles": [ role.id for role in member.roles[1:] ], # Remove @everyone
                    "created_at":str(member.created_at),
                    "joined_at":str(member.joined_at)
                }
                members_list.append(f"{member_info}")
    # Make emojis list
    emojis_list = [f"<{'a' if e.animated else ''}:{e.name}:{e.id}>" for e in discord_bot.emojis]
    # Add extras to system prompt
    system_prompt_extras = [
        f"Current date and time ({str(timezone)}): {dt.datetime.now(timezone).strftime('%b %-d %Y %H:%M:%S')}",
        f"Current model: {curr_model}",
        f"Custom emojis available: {' '.join(emojis_list) if emojis_list else 'None'}"
        ]
    if not is_dm:
        if not history_enabled:
            system_prompt_extras.append("Access to channel history is disabled. Only current conversation is visible.")
        system_prompt_extras.append(f"Server name: {new_msg.guild.name}, Channel name: {new_msg.channel.name}, Channel topic: {new_msg.channel.topic}")
        system_prompt_extras.append(f"Roles in the server:{roles_list}")
        system_prompt_extras.append(f"Users in the channel:{members_list}")
    else:
        system_prompt_extras.append(f"You are currently in a DM channel with user {new_msg.author.name}.")
    # Add content from wiki
    if wiki_pages:
        system_prompt_extras.append(f"Wiki pages: {wiki_pages}")
    
    full_system_prompt = "\n".join([system_prompt] + system_prompt_extras)
    messages.append(dict(role="system", content=full_system_prompt))

    messages = messages[::-1] # Reverse message order, because the list was generated from newer to older

    # Generate dump of chat history (for debug purposes)
    #with open("history.txt", "w") as f:
    #    for msg in messages:
    #        f.write(f"[{msg['role']}]: {msg['content']}\n")
    
    # Generate and send response message(s) (can be multiple if response is long) 
    openai_kwargs = dict(model=model, messages=messages, stream=True, extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body)
    max_message_length = 2000

    max_retries = 10 if curr_model.endswith(":free") else 0
    attempts = 0
    status_msg = None
    last_err = None

    # Helper to check if user deleted their message
    async def check_msg_deleted() -> bool:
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
            return False # Ignore temporary network/rate issues during the check

    while attempts <= max_retries:
        # Check before even attempting to hit the API
        if await check_msg_deleted():
            break

        response_msgs = []
        response_contents = [""]
        
        try:
            async with new_msg.channel.typing():
                async for chunk in await openai_client.chat.completions.create(**openai_kwargs):
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    content_delta = choice.delta.content or ""
                    if not content_delta and not response_contents[0]:
                        continue
                    if len(response_contents[-1] + content_delta) > max_message_length:
                        response_contents.append("")
                    response_contents[-1] += content_delta
                    if choice.finish_reason is not None:
                        break
                if not "".join(response_contents).strip():
                    raise ValueError("Empty response from API")

            # Check right after generation completes, before sending response parts
            if await check_msg_deleted():
                break

            # Send or edit messages
            for i, content in enumerate(response_contents):
                if i == 0 and status_msg:
                    await status_msg.edit(content=content)
                    response_msgs.append(status_msg)
                else:
                    reply_target = response_msgs[-1] if response_msgs else new_msg
                    new_resp = await reply_target.reply(content=content, suppress_embeds=True)
                    response_msgs.append(new_resp)

                msg_nodes[response_msgs[-1].id] = MsgNode(parent_msg=new_msg)
                await msg_nodes[response_msgs[-1].id].lock.acquire()

            break

        except Exception as e:
            # Check inside exception (catches edge-case where message was deleted exactly while the bot was trying to send/reply to it)
            if await check_msg_deleted():
                break

            error_str = str(e)
            retryable_errors = ("429", "Internal Server Error", "Empty response from API")

            # Add more attempts if the error is different
            if error_str != last_err and last_err is not None:
                max_retries += 1
            
            # Check if we should retry
            if attempts < max_retries and any(err in error_str for err in retryable_errors):
                attempts += 1
                status_text = f"`{error_str}`\nRetrying {attempts}/{max_retries}..."
                logging.warning(f"API error. Retrying {attempts}/{max_retries}... ({error_str})")
                
                if status_msg:
                    await status_msg.edit(content=status_text)
                else:
                    status_msg = await new_msg.reply(content=status_text, suppress_embeds=True)
                    
                await asyncio.sleep(2)
            else:
                # Max retries hit, or it's a fatal/non-retryable error
                error_message = f"`{error_str}`"
                logging.exception(f"Error while generating response: {error_str}")
                if status_msg:
                    await status_msg.edit(content=error_message)
                else:
                    await new_msg.reply(content=error_message, suppress_embeds=True)
                break
            
            last_err = error_str

    for response_msg in response_msgs:
        msg_nodes[response_msg.id].text = "".join(response_contents)
        msg_nodes[response_msg.id].lock.release()

    # Delete oldest MsgNodes (lowest message IDs) from the cache
    if (num_nodes := len(msg_nodes)) > MAX_MESSAGE_NODES:
        for msg_id in sorted(msg_nodes.keys())[: num_nodes - MAX_MESSAGE_NODES]:
            async with msg_nodes.setdefault(msg_id, MsgNode()).lock:
                msg_nodes.pop(msg_id, None)

async def main() -> None:
    if config.get("use_wiki", False):
        await fetch_wiki()

    await discord_bot.start(config["bot_token"])

try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass