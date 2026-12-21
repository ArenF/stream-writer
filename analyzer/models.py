import re
import tomllib
from pathlib import Path

from .common import ROOT, resolve

ROLES = {
    "model": ("기본", "dtw_preset"),
    "second_model": ("보조", "second_dtw"),
    "fallback_model": ("대체", "fallback_dtw"),
}
OFF = {"", "none", "off", "끄기", "없음"}
CLOUD_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5"]


def dtw_for(name):
    n = Path(name).name.lower()
    for key, preset in [("large-v3-turbo", "large.v3.turbo"), ("turbo", "large.v3.turbo"),
                        ("large-v3", "large.v3"), ("buzzasr", "large.v3"), ("large-v2", "large.v2"),
                        ("large-v1", "large.v1"), ("medium", "medium"), ("small", "small"),
                        ("base", "base"), ("tiny", "tiny")]:
        if key in n:
            return preset + (".en" if re.search(r"\.en\b|-en\b", n) and "large" not in preset else "")
    return ""


def model_files():
    d = ROOT / "models"
    if not d.exists():
        return []
    return sorted(p for p in d.glob("ggml-*.bin") if "silero" not in p.name)


def find_model(name):
    if name.lower() in OFF:
        return ""
    p = Path(name)
    if p.suffix == ".bin" and resolve(p).exists():
        return p.as_posix() if not p.is_absolute() else str(p)
    hits = [f for f in model_files() if f.stem == name or f.stem == f"ggml-{name}"]
    if not hits:
        hits = [f for f in model_files() if name.lower() in f.stem.lower()]
    if len(hits) == 1:
        return f"models/{hits[0].name}"
    names = ", ".join(short(f.name) for f in model_files()) or "(없음)"
    if len(hits) > 1:
        raise SystemExit(f"'{name}'에 맞는 모델이 여러 개예요: {', '.join(short(f.name) for f in hits)}")
    raise SystemExit(f"모델을 찾을 수 없어요: {name}\n사용 가능: {names}\n(파일 경로를 직접 줘도 돼요)")


def short(fname):
    return Path(fname).stem.removeprefix("ggml-")


def apply_overrides(cfg, model=None, second=None, fallback=None, cloud=None):
    t = cfg["transcribe"]
    changed = []
    for key, value in [("model", model), ("second_model", second), ("fallback_model", fallback)]:
        if value is None:
            continue
        path = find_model(value)
        if key == "model" and not path:
            raise SystemExit("기본 모델은 끌 수 없어요.")
        t[key] = path
        t[ROLES[key][1]] = dtw_for(path) if path else ""
        changed.append(key)
    if cloud is not None:
        cfg.setdefault("cloud_review", {})["model"] = cloud
        changed.append("cloud")
    return changed


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_toml_value(k)} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(type(v))


def save_local(updates, path=None):
    path = Path(path) if path else ROOT / "config.local.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for section, values in updates.items():
        data.setdefault(section, {}).update(values)
    lines = []
    for section, values in data.items():
        lines.append(f"[{section}]")
        lines += [f"{k} = {_toml_value(v)}" for k, v in values.items()]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def show_models(cfg):
    t = cfg["transcribe"]
    cc = cfg.get("cloud_review", {})
    print("현재 설정")
    for key, (label, dkey) in ROLES.items():
        v = t.get(key, "")
        dtw = t.get(dkey, "")
        print(f"  {label:<4} {key:<15} {short(v) if v else '(꺼짐)'}" + (f"  [DTW {dtw}]" if v and dtw else ""))
    state = "켜짐" if cc.get("enabled") else "꺼짐"
    print(f"  클라우드 cloud_model     {cc.get('model', CLOUD_MODELS[0])} ({state})")
    print("\n받아쓰기 모델 (models\\)")
    files = model_files()
    if not files:
        print("  (모델 파일이 없어요. README의 '설치' 참고)")
    for f in files:
        mark = ", ".join(r for n, r in [(Path(t.get(k) or "").name, ROLES[k][0]) for k in ROLES] if n == f.name)
        print(f"  {short(f.name):<22} {f.stat().st_size / 1e9:5.2f}GB  DTW {dtw_for(f.name) or '-':<15}"
              + (f" ← {mark}" if mark else ""))
    print("\n클라우드 모델 예시: " + ", ".join(CLOUD_MODELS))
