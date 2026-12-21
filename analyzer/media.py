import json

from .common import dirs, read_json, run, tool


def track_key(n):
    return f"track{n}"


def track_label(n):
    return f"TRACK {n}"


def ffprobe_info(cfg, video):
    r = run([tool(cfg, "ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", video])
    data = json.loads(r.stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    tracks = []
    for i, s in enumerate(audio):
        tags = s.get("tags", {})
        tracks.append({
            "track": i + 1,
            "codec": s.get("codec_name"),
            "channels": s.get("channels"),
            "sample_rate": s.get("sample_rate"),
            "title": tags.get("title") or tags.get("handler_name") or "",
        })
    return {
        "video": str(video),
        "duration": float(data["format"]["duration"]),
        "video_stream": None if v is None else {
            "codec": v.get("codec_name"), "width": v.get("width"),
            "height": v.get("height"), "fps": v.get("avg_frame_rate"),
        },
        "audio_tracks": tracks,
    }


def load_selection(cfg, video):
    work, _ = dirs(cfg, video)
    p = work / "tracks.json"
    return read_json(p)["selected"] if p.exists() else None
