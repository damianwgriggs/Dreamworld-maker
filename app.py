import os
import json
import shutil
import base64
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import butter, lfilter
from kokoro import KPipeline
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from moviepy import (
    ImageClip,
    AudioFileClip,
    VideoFileClip,
    CompositeAudioClip,
    concatenate_videoclips,
)

load_dotenv()

st.set_page_config(
    page_title="The Sandbox Studio",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Force pure black (#000000) background, pure white (#FFFFFF) text,
# crisp white outlines on every input box, and clear full-label buttons.
st.markdown(
    """
    <style>
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], section.main {
            background-color: #000000 !important;
            color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] {
            display: none !important;
        }
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 4rem !important;
            max-width: 1350px !important;
        }
        h1, h2, h3, h4, p, span, label, div, li {
            color: #FFFFFF !important;
        }

        /* Crisp white outlines on every input box, dropdown, table, and uploader */
        input, textarea, select,
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div,
        [data-baseweb="select"] > div,
        [data-testid="stDataFrame"],
        [data-testid="stFileUploader"] section {
            background-color: #0A0A0A !important;
            color: #FFFFFF !important;
            border: 2px solid #FFFFFF !important;
            border-radius: 6px !important;
        }

        /* High-contrast full-text buttons */
        .stButton > button {
            background-color: #000000 !important;
            color: #FFFFFF !important;
            border: 2px solid #FFFFFF !important;
            border-radius: 6px !important;
            padding: 0.65rem 1.2rem !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
        }
        .stButton > button:hover {
            background-color: #FFFFFF !important;
            color: #000000 !important;
        }
        .stButton > button:hover * {
            color: #000000 !important;
        }

        /* Right-hand navigation radio buttons */
        div[role="radiogroup"] {
            gap: 0.65rem;
        }
        div[role="radiogroup"] label {
            background-color: #0A0A0A !important;
            border: 2px solid #FFFFFF !important;
            border-radius: 6px !important;
            padding: 0.7rem 0.9rem !important;
            width: 100% !important;
            cursor: pointer !important;
        }
        div[role="radiogroup"] label:has(input:checked) {
            background-color: #FFFFFF !important;
        }
        div[role="radiogroup"] label:has(input:checked) * {
            color: #000000 !important;
            font-weight: 800 !important;
        }

        hr {
            border-color: #444444 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BIBLE_PATH = Path("world_bible.json")
ASSETS_DIR = Path("assets")
EPISODES_DIR = Path("episodes")
CHAT_DIR = Path("chat_logs")
ASSETS_DIR.mkdir(exist_ok=True)
EPISODES_DIR.mkdir(exist_ok=True)
CHAT_DIR.mkdir(exist_ok=True)
VANITY_PATH = ASSETS_DIR / "vanity_card.mp4"

NOTE_FREQS = {
    "C2": 65.41, "D2": 73.42, "E2": 82.41, "F2": 87.31, "G2": 98.00, "A2": 110.00, "B2": 123.47,
    "C3": 130.81, "D3": 146.83, "E3": 164.81, "F3": 174.61, "G3": 196.00, "A3": 220.00, "B3": 246.94,
    "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00, "A4": 440.00, "B4": 493.88,
}


@st.cache_resource
def get_kokoro_pipeline():
    # Cached local Kokoro-82M English TTS model (zero API limits, runs locally)
    return KPipeline(lang_code="a")


def make_blank_world(episode_num: int = 1) -> dict:
    return {
        "show_title": "The Sandbox",
        "episode_number": episode_num,
        "episode_theme": "",
        "world_rules": [],
        "characters": [{"name": "", "role": "", "viewer": ""}],
        "locations": [{"name": "", "description": "", "viewer": ""}],
        "factions": [{"name": "", "description": "", "viewer": ""}],
        "episode_memory": [],
    }


# --- PROCEDURAL SYMPHONY & SFX SYNTHESIZER ---
def lowpass(data: np.ndarray, cutoff: float, sr: int = 44100) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(4, min(cutoff / nyq, 0.99), btype="low")
    return lfilter(b, a, data)


def synthesize_scene_audio(chords: list, sfx_type: str, duration: float, out_wav: Path, sr: int = 44100) -> None:
    total_samples = int(sr * duration)
    t = np.linspace(0, duration, total_samples, endpoint=False)
    mix = np.zeros(total_samples, dtype=np.float64)

    if not chords:
        chords = [["D3", "F3", "A3"], ["C3", "E3", "G3"]]
    seg_len = total_samples // len(chords)

    for idx, chord in enumerate(chords):
        start = idx * seg_len
        end = total_samples if idx == len(chords) - 1 else (idx + 1) * seg_len
        seg_t = np.linspace(0, (end - start) / sr, end - start, endpoint=False)
        env = np.sin(np.pi * np.clip(seg_t / ((end - start) / sr), 0, 1)) ** 0.6

        chord_wave = np.zeros_like(seg_t)
        for note in chord:
            freq = NOTE_FREQS.get(note.upper().strip(), 146.83)
            chord_wave += (
                0.5 * np.sin(2 * np.pi * freq * seg_t)
                + 0.3 * np.sin(2 * np.pi * (freq * 1.004) * seg_t)
                + 0.2 * np.sin(2 * np.pi * (freq * 0.5) * seg_t)
            )
        mix[start:end] += (chord_wave / max(len(chord), 1)) * env * 0.14

    rng = np.random.default_rng(42)
    noise = rng.normal(0, 1, total_samples)
    sfx = sfx_type.lower().strip()

    if sfx == "wind":
        mix += lowpass(noise, 450, sr) * (0.08 + 0.05 * np.sin(2 * np.pi * 0.2 * t))
    elif sfx == "rain":
        mix += lowpass(noise, 2400, sr) * 0.06
    elif sfx == "thunder":
        boom_env = np.exp(-1.2 * np.maximum(t - 1.5, 0)) * (t >= 1.5)
        mix += lowpass(noise, 140, sr) * boom_env * 0.55
    elif sfx == "sonar_ping":
        ping_t = t % 4.5
        ping_env = np.exp(-3.5 * ping_t)
        mix += np.sin(2 * np.pi * 880 * ping_t) * ping_env * 0.12
    elif sfx == "engine_hum":
        mix += (np.sin(2 * np.pi * 55 * t) + 0.5 * np.sin(2 * np.pi * 110 * t)) * 0.09
    elif sfx == "chime":
        chime_env = np.exp(-1.8 * t)
        mix += (np.sin(2 * np.pi * 523.25 * t) + 0.6 * np.sin(2 * np.pi * 783.99 * t)) * chime_env * 0.18

    mix = np.clip(mix, -0.95, 0.95)
    wavfile.write(str(out_wav), sr, np.int16(mix * 32767))


# --- WORLD & RESET HELPERS ---
def load_bible() -> dict:
    if not BIBLE_PATH.exists():
        blank = make_blank_world(1)
        save_bible(blank)
        return blank
    with open(BIBLE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_bible(data: dict) -> None:
    with open(BIBLE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def wipe_entire_world(keep_episode_num: int) -> dict:
    """Completely destroys the old world, characters, locations, factions, rules, and temp files."""
    fresh = make_blank_world(keep_episode_num)
    save_bible(fresh)
    for temp_folder in EPISODES_DIR.glob("temp_ep_*"):
        if temp_folder.is_dir():
            shutil.rmtree(temp_folder, ignore_errors=True)
    return fresh


def clean_rows(rows: list) -> list:
    return [r for r in rows if any(str(v).strip() for v in r.values())]


def get_client() -> OpenAI:
    key = os.getenv("XAI_API_KEY", "").strip()
    if not key:
        st.error("Your XAI_API_KEY is missing from the .env file. Add it there and reload this page.")
        st.stop()
    return OpenAI(api_key=key, base_url="https://api.x.ai/v1")


def parse_text_file_into_world(raw_text: str, current_ep: int) -> dict:
    """Uses Grok to sort a raw .txt file into the exact UI fields cleanly."""
    client = get_client()
    resp = client.chat.completions.create(
        model="grok-4.3",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise data-sorting assistant. Read the user's episode text file and organize its contents "
                    "into exact structured fields without losing any details. Return ONLY valid JSON with these exact keys:\n"
                    "1. 'episode_theme': string containing the full premise, setting, and starting plot sparks.\n"
                    "2. 'world_rules': list of strings (one rule per item).\n"
                    "3. 'characters': list of objects {'name': str, 'role': str, 'viewer': str} (default viewer to 'Studio Creator' if none mentioned).\n"
                    "4. 'locations': list of objects {'name': str, 'description': str, 'viewer': str}.\n"
                    "5. 'factions': list of objects {'name': str, 'description': str, 'viewer': str}."
                ),
            },
            {"role": "user", "content": raw_text[:25000]},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    parsed = json.loads(resp.choices[0].message.content)
    fresh = make_blank_world(current_ep)
    fresh["episode_theme"] = parsed.get("episode_theme", "")
    fresh["world_rules"] = parsed.get("world_rules", [])
    fresh["characters"] = parsed.get("characters") or [{"name": "", "role": "", "viewer": ""}]
    fresh["locations"] = parsed.get("locations") or [{"name": "", "description": "", "viewer": ""}]
    fresh["factions"] = parsed.get("factions") or [{"name": "", "description": "", "viewer": ""}]
    return fresh


bible = load_bible()

# --- MAIN LAYOUT: WORKSPACE ON LEFT, NAVIGATION ON RIGHT ---
workspace_col, nav_col = st.columns([3.5, 1.2], gap="large")

with nav_col:
    st.markdown("## The Sandbox")
    st.write("Select a section below to build your world, collect chat logs, or render an episode:")
    active_section = st.radio(
        "Studio Sections",
        options=[
            "1. Episode & World Premise",
            "2. Characters, Locations & Factions",
            "3. Upload Studio Vanity Card",
            "4. Build & Render Episode MP4",
            "5. Collect & Read Chat Logs",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    api_ok = bool(os.getenv("XAI_API_KEY", "").strip())
    has_world = bool(bible.get("episode_theme", "").strip() or clean_rows(bible.get("characters", [])))
    saved_logs = sorted(CHAT_DIR.glob("*"))
    st.write(f"**Current Episode:** #{bible['episode_number']}")
    st.write(f"**Active World Status:** {'Loaded' if has_world else 'Blank Slate'}")
    st.write(f"**Saved Chat Logs:** {len(saved_logs)} file(s)")
    st.write(f"**xAI API Key:** {'Loaded' if api_ok else 'Missing in .env'}")
    st.write(f"**Vanity Card:** {'Uploaded' if VANITY_PATH.exists() else 'Not uploaded yet'}")

    st.write("")
    if st.button("Save Current World Settings", use_container_width=True):
        save_bible(bible)
        st.success("Current world settings saved.")

    st.write("")
    if st.button("Wipe Entire World & Start Blank Slate", use_container_width=True):
        bible = wipe_entire_world(int(bible["episode_number"]))
        st.success("Old world completely destroyed. Everything is reset to a blank slate.")
        st.rerun()


# --- LEFT WORKSPACE AREA ---
with workspace_col:
    # SECTION 1: EPISODE & WORLD PREMISE + AUTO-FILL UPLOADER
    if active_section == "1. Episode & World Premise":
        st.header("1. Episode & World Premise")
        st.write("Upload a single .txt story file to auto-fill all boxes across Sections 1 and 2, or type your episode setup manually below.")
        st.divider()

        st.subheader("Fast Auto-Fill: Upload a World Text File (.txt or .md)")
        st.write("Drop a plain text file containing your premise, rules, characters, locations, and factions. The studio will automatically sort everything into the boxes below and in Section 2.")
        world_txt_upload = st.file_uploader(
            "Upload World Text File",
            type=["txt", "md"],
            label_visibility="collapsed",
        )
        if world_txt_upload is not None:
            if st.button("Auto-Sort Uploaded Text File Into All Boxes"):
                with st.spinner("Reading your text file and sorting premise, rules, characters, locations, and factions..."):
                    raw_content = world_txt_upload.read().decode("utf-8", errors="replace")
                    bible = parse_text_file_into_world(raw_content, int(bible["episode_number"]))
                    save_bible(bible)
                st.success("Done! All boxes in Section 1 and Section 2 have been auto-filled from your file.")
                st.rerun()

        st.divider()
        st.subheader("Episode Number")
        st.write("Enter the episode number for this brand-new world.")
        bible["episode_number"] = st.number_input(
            "Episode Number Input",
            min_value=1,
            value=int(bible["episode_number"]),
            label_visibility="collapsed",
        )

        st.write("")
        st.subheader("One-Off Episode Premise & Starting Sparks")
        st.write("Write the world, setting, and starting plot threads for this episode. Grok uses these as a springboard and invents wild twists of its own.")
        bible["episode_theme"] = st.text_area(
            "Episode Premise Input",
            value=bible["episode_theme"],
            height=150,
            placeholder="Describe your world and starting plot sparks here...",
            label_visibility="collapsed",
        )

        st.write("")
        st.subheader("World Rules for This Episode Only")
        st.write("Write one rule per line. Grok uses these rules to keep this single episode coherent from start to finish.")
        rules_text = st.text_area(
            "World Rules Input",
            value="\n".join(bible["world_rules"]),
            height=160,
            placeholder="Write one universe rule per line...",
            label_visibility="collapsed",
        )
        bible["world_rules"] = [r.strip() for r in rules_text.splitlines() if r.strip()]

        st.write("")
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if st.button("Save Episode Premise & Rules", use_container_width=True):
                save_bible(bible)
                st.success("Premise and rules saved.")
        with col_b2:
            if st.button("Destroy Old World & Reset All Fields", use_container_width=True):
                bible = wipe_entire_world(int(bible["episode_number"]))
                st.success("Old world wiped out. All fields are now blank.")
                st.rerun()

    # SECTION 2: CHARACTERS, LOCATIONS & FACTIONS
    elif active_section == "2. Characters, Locations & Factions":
        st.header("2. Characters, Locations & Factions")
        st.write("Review or edit the cast, locations, and groups auto-filled from your text file (or add your own manually). Everything here gets wiped after the episode ends.")
        st.divider()

        st.subheader("Characters Table")
        st.write("Click inside cells to type, or click the bottom row to add a character for this episode.")
        bible["characters"] = st.data_editor(
            bible["characters"],
            num_rows="dynamic",
            use_container_width=True,
            key="chars_ed",
        )

        st.write("")
        st.subheader("Locations & Settings Table")
        st.write("List the locations where scenes in this episode will take place.")
        bible["locations"] = st.data_editor(
            bible["locations"],
            num_rows="dynamic",
            use_container_width=True,
            key="locs_ed",
        )

        st.write("")
        st.subheader("Factions & Groups Table")
        st.write("List any rival groups, organizations, or crews involved in this episode.")
        bible["factions"] = st.data_editor(
            bible["factions"],
            num_rows="dynamic",
            use_container_width=True,
            key="factions_ed",
        )

        st.write("")
        if st.button("Save Characters, Locations & Factions"):
            save_bible(bible)
            st.success("Characters, locations, and factions saved.")

    # SECTION 3: UPLOAD STUDIO VANITY CARD
    elif active_section == "3. Upload Studio Vanity Card":
        st.header("3. Upload Studio Vanity Card")
        st.write("Upload your studio outro video (.mp4). Unlike the story world, your vanity card stays saved permanently across all episodes.")
        st.divider()

        st.subheader("Select Vanity Card Video File (.mp4)")
        st.write("Choose a 16:9 MP4 video file from your computer to attach automatically at the end of every episode.")
        vanity_upload = st.file_uploader(
            "Upload Vanity Card MP4",
            type=["mp4"],
            label_visibility="collapsed",
        )
        if vanity_upload:
            VANITY_PATH.write_bytes(vanity_upload.read())
            st.success("Studio vanity card saved.")

        if VANITY_PATH.exists():
            st.write("")
            st.subheader("Currently Saved Vanity Card Preview")
            st.video(str(VANITY_PATH))

    # SECTION 4: BUILD & RENDER EPISODE MP4
    elif active_section == "4. Build & Render Episode MP4":
        st.header(f"4. Build & Render Episode #{bible['episode_number']}")
        st.write("Generates your standalone 2D animated episode from start to finish, attaches your vanity card, and optionally destroys the old world automatically when finished.")
        st.divider()

        st.subheader("Step A: Choose Number of Story Scenes")
        st.write("Each scene generates ~90 seconds of narration, a custom 2D cartoon illustration, and procedural music/SFX. Use 3 scenes for a quick 2-minute test (~$0.06) or 35 scenes for a full 1-hour Premiere (~$0.75).")
        num_beats = st.slider(
            "Number of Story Scenes",
            min_value=2,
            max_value=45,
            value=3,
            label_visibility="collapsed",
        )
        est_mins = round(num_beats * 1.4, 1)
        est_cost = round(num_beats * 0.022, 2)
        st.write(f"**Estimated Video Length:** ~{est_mins} minutes  |  **Estimated xAI Credit Cost:** ~${est_cost}")

        st.write("")
        st.subheader("Step B: Choose Local Narrator Voice (Kokoro-82M)")
        st.write("Runs locally on your computer with zero API limits or length cutoffs.")
        voice_choice = st.selectbox(
            "Narrator Voice Selection",
            [
                "am_michael",
                "am_fenrir",
                "am_adam",
                "af_heart",
                "af_bella",
            ],
            label_visibility="collapsed",
        )

        st.write("")
        st.subheader("Step C: Post-Render World Wipe")
        auto_wipe = st.checkbox(
            "Automatically wipe out this entire world after the episode MP4 finishes rendering (recommended)",
            value=True,
        )

        st.write("")
        if st.button("Generate Complete Episode MP4 Video"):
            if not bible.get("episode_theme", "").strip() and not clean_rows(bible.get("characters", [])):
                st.error("Your world is currently a blank slate! Upload a text file in Section 1 or fill in Sections 1 and 2 first.")
                st.stop()

            save_bible(bible)
            client = get_client()
            tts_pipe = get_kokoro_pipeline()
            ep_num = int(bible["episode_number"])
            temp_dir = EPISODES_DIR / f"temp_ep_{ep_num:02d}"
            temp_dir.mkdir(exist_ok=True)

            world_context = {
                "show_title": bible["show_title"],
                "episode_number": ep_num,
                "episode_theme": bible["episode_theme"],
                "world_rules": bible["world_rules"],
                "characters": clean_rows(bible["characters"]),
                "locations": clean_rows(bible["locations"]),
                "factions": clean_rows(bible["factions"]),
            }

            progress = st.progress(0)
            status = st.empty()
            scene_memory = []
            clips = []

            for i in range(1, num_beats + 1):
                status.info(f"Building Scene {i} of {num_beats}: Writing story & twists, composing symphony & SFX, generating local voice and 2D cartoon art...")
                is_end = i == num_beats
                pacing_note = (
                    "FINAL SCENE: Tie all twists and subplots together and conclude this entire world and story with a wild, unforgettable finale."
                    if is_end
                    else (
                        f"Scene {i} of {num_beats}: Have a mind of your own! Use the premise and world rules as a springboard, "
                        "but surprise the audience with unexpected twists, escalating betrayals, new side characters, or sudden plot turns "
                        "while staying internally consistent with everything that happened in prior scenes."
                    )
                )

                episode_so_far = "\n\n".join(scene_memory) if scene_memory else "Opening scene of this brand-new world."

                resp = client.chat.completions.create(
                    model="grok-4.3",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are the showrunner, narrator, and composer of 'The Sandbox', an unpredictable 2D animated anthology series where every episode is a self-contained world that ends forever when the episode finishes. "
                                "Have a mind of your own: treat the user's premise and cast as starting sparks, weave multiple plot threads together, and actively invent clever twists, double-crosses, and hilarious or dramatic escalations on your own. "
                                "Keep strict internal continuity across all scenes within THIS episode and strictly obey every World Rule. Return ONLY valid JSON with keys:\n"
                                "1. 'narration': ~150 words of vivid spoken story, no stage directions.\n"
                                "2. 'image_prompt': detailed 16:9 2D cartoon animation scene description explicitly matching the World Rules for how characters look, no text in image.\n"
                                "3. 'music_chords': list of 3 or 4 chords using note names C2-B4, e.g. [[\"D3\",\"F3\",\"A3\"], [\"A2\",\"C3\",\"E3\"], [\"G2\",\"B2\",\"D3\"]].\n"
                                "4. 'sfx_type': one of ['wind', 'rain', 'thunder', 'sonar_ping', 'engine_hum', 'chime']."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"WORLD BIBLE:\n{json.dumps(world_context)}\n\nSCENES SO FAR IN THIS EPISODE:\n{episode_so_far[-18000:]}\n\nTASK: {pacing_note}",
                        },
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.92,
                )
                beat = json.loads(resp.choices[0].message.content)
                scene_memory.append(f"[Scene {i}] {beat['narration']}")

                # 1. Generate 2D cartoon scene art via xAI Grok Imagine
                img_resp = client.images.generate(
                    model="grok-imagine-image-2.0",
                    prompt=(
                        "2D hand-drawn cartoon animation still, bold clean ink outlines, flat cel-shaded colors, "
                        f"classic animated sitcom TV show style, strictly 2D illustration, no photorealism, no 3D render: {beat['image_prompt']}"
                    ),
                    response_format="b64_json",
                    extra_body={"aspect_ratio": "16:9"},
                )
                img_path = temp_dir / f"scene_{i:02d}.jpg"
                img_path.write_bytes(base64.b64decode(img_resp.data[0].b64_json))

                # 2. Generate unlimited local narration via Kokoro-82M
                aud_path = temp_dir / f"scene_{i:02d}.wav"
                audio_chunks = [audio for _, _, audio in tts_pipe(beat["narration"], voice=voice_choice, speed=1.0)]
                full_narration_audio = np.concatenate(audio_chunks)
                sf.write(str(aud_path), full_narration_audio, 24000)

                voice_clip = AudioFileClip(str(aud_path))
                scene_dur = voice_clip.duration + 1.2

                # 3. Synthesize procedural ambient symphony & SFX
                score_path = temp_dir / f"score_{i:02d}.wav"
                synthesize_scene_audio(
                    chords=beat.get("music_chords", []),
                    sfx_type=beat.get("sfx_type", "wind"),
                    duration=scene_dur,
                    out_wav=score_path,
                )
                score_clip = AudioFileClip(str(score_path))

                mixed_scene_audio = CompositeAudioClip([voice_clip, score_clip])
                scene_clip = (
                    ImageClip(str(img_path))
                    .resized((1920, 1080))
                    .with_duration(scene_dur)
                    .with_audio(mixed_scene_audio)
                )
                clips.append(scene_clip)
                progress.progress(int((i / num_beats) * 85))

            status.info("Stitching all scenes and your studio vanity card into the final MP4 video...")
            video = concatenate_videoclips(clips, method="compose")

            if VANITY_PATH.exists():
                vanity = VideoFileClip(str(VANITY_PATH)).resized((1920, 1080))
                video = concatenate_videoclips([video, vanity], method="compose")

            out_mp4 = EPISODES_DIR / f"The_Sandbox_Episode_{ep_num:02d}.mp4"
            video.write_videofile(str(out_mp4), fps=24, codec="libx264", audio_codec="aac", threads=4)

            next_ep = ep_num + 1
            if auto_wipe:
                bible = wipe_entire_world(next_ep)
            else:
                bible["episode_number"] = next_ep
                save_bible(bible)

            progress.progress(100)
            status.success(f"Episode #{ep_num} finished and saved to {out_mp4}! Old world wiped—ready for Episode #{next_ep}.")
            st.video(str(out_mp4))

    # SECTION 5: COLLECT & READ CHAT LOGS (NO AI PROCESSING)
    elif active_section == "5. Collect & Read Chat Logs":
        st.header("5. Collect & Read YouTube Chat Logs")
        st.write("Save the raw YouTube chat transcript from your Premiere here so you can read through viewer ideas yourself and write the next episode's text file.")
        st.divider()

        st.subheader("Option A: Upload a Chat Transcript File (.txt or .csv)")
        st.write("If you exported or downloaded a chat file, drop it here to save it into your studio chat_logs folder.")
        chat_upload = st.file_uploader(
            "Upload Chat File",
            type=["txt", "csv"],
            label_visibility="collapsed",
        )
        if chat_upload:
            save_name = CHAT_DIR / f"Episode_{max(1, int(bible['episode_number']) - 1):02d}_{chat_upload.name}"
            save_name.write_bytes(chat_upload.read())
            st.success(f"Chat file saved to {save_name}")

        st.write("")
        st.subheader("Option B: Paste Raw Chat Transcript to Save")
        st.write("Copy the chat messages from your YouTube Premiere, paste them into the box below, and click Save.")
        log_ep_num = st.number_input(
            "Which episode is this chat log from?",
            min_value=1,
            value=max(1, int(bible["episode_number"]) - 1),
        )
        pasted_chat = st.text_area(
            "Paste Raw Chat Messages Here",
            height=220,
            placeholder="Paste copied YouTube live chat messages here...",
            label_visibility="collapsed",
        )

        st.write("")
        if st.button("Save Chat Transcript File to Studio Folder") and pasted_chat.strip():
            out_txt = CHAT_DIR / f"Episode_{int(log_ep_num):02d}_Chat_Log.txt"
            out_txt.write_text(pasted_chat.strip(), encoding="utf-8")
            st.success(f"Saved chat transcript to {out_txt}")

        saved_files = sorted(CHAT_DIR.glob("*"))
        if saved_files:
            st.divider()
            st.subheader("Read Saved Chat Logs")
            st.write("Select a saved chat file below to read through viewer suggestions while you design your next episode.")
            selected_file = st.selectbox(
                "Select Saved Chat File",
                options=saved_files,
                format_func=lambda p: p.name,
                label_visibility="collapsed",
            )
            filter_word = st.text_input(
                "Optional Keyword Filter (leave blank to show full chat log)",
                placeholder="Type a word like 'character', 'world', or a username to filter lines...",
            )

            content = selected_file.read_text(encoding="utf-8", errors="replace")
            if filter_word.strip():
                lines = [ln for ln in content.splitlines() if filter_word.lower() in ln.lower()]
                display_text = "\n".join(lines) if lines else "No chat lines matched that keyword."
            else:
                display_text = content

            st.text_area(
                "Saved Chat Log Viewer",
                value=display_text,
                height=300,
                label_visibility="collapsed",
            )

            st.write("")
            if st.button("Delete Selected Chat Log File"):
                selected_file.unlink(missing_ok=True)
                st.success(f"Deleted {selected_file.name}")
                st.rerun()