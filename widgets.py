"""Reusable Streamlit widgets."""
from pathlib import Path

import streamlit as st

from ui_utils import LIBRARY, list_video_folders, videos_in


@st.cache_data(ttl=30, show_spinner="Scanning video library…")
def _folders() -> list[str]:
    return [str(f) for f in list_video_folders()]


def refresh_library():
    _folders.clear()


def video_picker(state_key: str, label: str = "Video") -> Path | None:
    """Two searchable dropdowns: folder, then video in it. Remembers the choice in
    st.session_state[state_key] so other pages can preselect a video."""
    folders = _folders()
    if not folders:
        return None
    current = st.session_state.get(state_key)
    cur_folder = str(Path(current).parent) if current else None
    nice = lambda f: str(Path(f).relative_to(LIBRARY)) if Path(f) != LIBRARY else "(library root)"

    c1, c2 = st.columns([1, 1])
    folder = c1.selectbox(f"📁 Folder ({len(folders)}) — type to search", folders, format_func=nice,
                          index=folders.index(cur_folder) if cur_folder in folders else 0)
    vids = [str(v) for v in videos_in(folder)]
    if not vids:
        return None
    video = c2.selectbox(f"🎞️ {label} ({len(vids)})", vids, format_func=lambda v: Path(v).name,
                         index=vids.index(current) if current in vids else 0)
    st.session_state[state_key] = video
    return Path(video)
