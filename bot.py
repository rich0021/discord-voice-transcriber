import discord
from discord.ext import commands
import os
import asyncio
import datetime
import subprocess
from faster_whisper import WhisperModel
from functools import partial

TOKEN = os.getenv("DISCORD_TOKEN")
MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")
LANGUAGE = os.getenv("LANGUAGE", "id")
CHUNK_INTERVAL = 5 * 60  # 5 minutes in seconds

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True
intents.members = True

bot = commands.Bot(command_prefix="!", intents=intents)

print("Loading Whisper model...")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
print("Whisper model loaded.")

chunk_tasks = {}
session_paths = {}
chunk_indices = {}
done_events = {}
final_chunks = {}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def convert_audio(input_path: str) -> str:
    """Convert Discord WAV to clean 16kHz mono WAV that Whisper prefers."""
    output_path = input_path.replace(".wav", "_converted.wav")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        output_path
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()}")
    return output_path


def transcribe_file(file_path):
    converted = convert_audio(file_path)
    segments, _ = model.transcribe(
        converted,
        language=LANGUAGE,
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=500,
            speech_pad_ms=400,
        )
    )
    return " ".join(segment.text for segment in segments).strip()


async def process_sink(sink: discord.sinks.WaveSink, guild_id: int, chunk_label: str):
    base_path = session_paths.get(guild_id)
    if not base_path:
        print(f"No session path found for guild {guild_id}, skipping.")
        return

    loop = asyncio.get_event_loop()

    for user_id, audio in sink.audio_data.items():
        try:
            user = bot.get_user(user_id)
            username = user.name if user else str(user_id)

            file_path = f"{base_path}/{username}_{chunk_label}.wav"
            audio.file.seek(0)
            with open(file_path, "wb") as f:
                f.write(audio.file.read())

            if os.path.getsize(file_path) < 10000:
                print(f"Skipping {username} [{chunk_label}] — audio too short.")
                continue

            print(f"Transcribing [{chunk_label}] for {username}...")

            transcript = await loop.run_in_executor(
                None, partial(transcribe_file, file_path)
            )

            if transcript:
                timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                with open(f"{base_path}/transcript.txt", "a", encoding="utf-8") as t:
                    t.write(f"\n[{username} | {timestamp}]\n{transcript}\n")
                print(f"Done [{chunk_label}] {username}: {transcript[:80]}...")
            else:
                print(f"No speech detected for {username} [{chunk_label}]")

        except Exception as e:
            print(f"Error processing chunk for user {user_id}: {e}")

    # If stop was called, signal that we're fully done
    if final_chunks.get(guild_id) and guild_id in done_events:
        done_events[guild_id].set()


def make_chunk_callback(guild_id: int, label: str):
    """Callback for mid-session chunks."""
    async def chunk_callback(sink: discord.sinks.WaveSink, channel: discord.TextChannel, *args):
        await process_sink(sink, guild_id, label)
    return chunk_callback


async def chunking_loop(ctx):
    guild_id = ctx.guild.id

    while True:
        await asyncio.sleep(CHUNK_INTERVAL)

        voice_client = ctx.voice_client
        if not voice_client or not voice_client.is_connected():
            break
        if not voice_client.recording:
            break

        chunk_indices[guild_id] = chunk_indices.get(guild_id, 1) + 1
        next_index = chunk_indices[guild_id]
        next_label = f"chunk{next_index:03d}"

        print(f"Auto-chunking: rotating to [{next_label}] for guild {guild_id}...")

        # Stop triggers the currently registered callback
        voice_client.stop_recording()
        await asyncio.sleep(1)

        # Restart with next label baked in
        if voice_client and voice_client.is_connected():
            voice_client.start_recording(
                discord.sinks.WaveSink(),
                make_chunk_callback(guild_id, next_label),
                ctx.channel,
            )


@bot.event
async def on_ready():
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")


@bot.command()
async def join(ctx):
    if ctx.author.voice:
        await ctx.author.voice.channel.connect()
        await ctx.send("Joined voice channel.")
    else:
        await ctx.send("You must be in a voice channel first.")


@bot.command()
async def record(ctx):
    if not ctx.voice_client:
        await ctx.send("I'm not in a voice channel. Use `!join` first.")
        return
    if ctx.voice_client.recording:
        await ctx.send("Already recording.")
        return

    guild_id = ctx.guild.id

    now = datetime.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H-%M-%S")
    session_paths[guild_id] = f"recordings/{guild_id}/{date_str}/{time_str}"
    ensure_dir(session_paths[guild_id])

    chunk_indices[guild_id] = 1
    final_chunks.pop(guild_id, None)  # clear any leftover from previous session
    done_events.pop(guild_id, None)

    ctx.voice_client.start_recording(
        discord.sinks.WaveSink(),
        make_chunk_callback(guild_id, "chunk001"),
        ctx.channel,
    )

    task = asyncio.create_task(chunking_loop(ctx))
    chunk_tasks[guild_id] = task

    await ctx.send(f"Recording started. Transcribing every 5 minutes automatically.\nSession: `{date_str}/{time_str}`")


@bot.command()
async def stop(ctx):
    if not ctx.voice_client or not ctx.voice_client.recording:
        await ctx.send("Not currently recording.")
        return

    guild_id = ctx.guild.id

    # Cancel chunking loop so it doesn't restart recording after stop
    task = chunk_tasks.pop(guild_id, None)
    if task:
        task.cancel()

    # Mark as final before stopping so process_sink knows to set the event
    final_chunks[guild_id] = True
    done_events[guild_id] = asyncio.Event()

    # Just stop — fires whatever callback was last registered
    ctx.voice_client.stop_recording()
    await ctx.send("Stopping recording and transcribing... please wait.")

    # Wait until process_sink signals it's truly done
    try:
        await asyncio.wait_for(done_events[guild_id].wait(), timeout=300)
        await ctx.send("Transcription complete! Use `!transcript` to get the file.")
    except asyncio.TimeoutError:
        await ctx.send("Transcription timed out — check `!transcript` shortly.")

    chunk_indices.pop(guild_id, None)
    done_events.pop(guild_id, None)
    final_chunks.pop(guild_id, None)


@bot.command()
async def leave(ctx):
    if ctx.voice_client:
        task = chunk_tasks.pop(ctx.guild.id, None)
        if task:
            task.cancel()

        if ctx.voice_client.recording:
            ctx.voice_client.stop_recording()

        session_paths.pop(ctx.guild.id, None)
        chunk_indices.pop(ctx.guild.id, None)
        done_events.pop(ctx.guild.id, None)
        final_chunks.pop(ctx.guild.id, None)

        await ctx.voice_client.disconnect()
        await ctx.send("Left voice channel.")
    else:
        await ctx.send("I'm not in a voice channel.")


@bot.command()
async def transcript(ctx):
    guild_id = ctx.guild.id

    if guild_id in session_paths:
        transcript_path = f"{session_paths[guild_id]}/transcript.txt"
    else:
        guild_dir = f"recordings/{guild_id}"
        if not os.path.exists(guild_dir):
            await ctx.send("No recordings found.")
            return

        latest_session = None
        for date_folder in sorted(os.listdir(guild_dir), reverse=True):
            date_path = f"{guild_dir}/{date_folder}"
            if os.path.isdir(date_path):
                time_folders = sorted(os.listdir(date_path), reverse=True)
                if time_folders:
                    latest_session = f"{date_path}/{time_folders[0]}"
                    break

        if not latest_session:
            await ctx.send("No recordings found.")
            return

        transcript_path = f"{latest_session}/transcript.txt"

    if os.path.exists(transcript_path):
        await ctx.send(file=discord.File(transcript_path))
    else:
        await ctx.send("No transcript found for the latest session.")


bot.run(TOKEN)