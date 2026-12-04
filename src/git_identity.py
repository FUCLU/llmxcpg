"""Git commit identity inspection, local author locking, and GitHub sync for LLMxCPG."""
from pathlib import Path
import re
import shutil
import subprocess
import sys

from src.kaggle_bridge import ROOT, load_config, save_config


def _find_git_bin() -> str | None:
    """Return a working git executable path (handles Windows MSYS fallback)."""
    candidates = []
    which_git = shutil.which("git")
    if which_git:
        candidates.append(which_git)
    for win_path in (
        r"C:\Program Files\Git\cmd\git.exe",
        r"C:\Program Files\Git\bin\git.exe",
    ):
        if Path(win_path).is_file() and win_path not in candidates:
            candidates.append(win_path)
    for candidate in candidates:
        try:
            probe = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=5)
            if probe.returncode == 0:
                return candidate
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def _run_git(git_bin: str, args: list[str], repo_dir: Path, timeout: int = 10) -> subprocess.CompletedProcess:
    return subprocess.run(
        [git_bin, *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def get_git_identity_info(repo_dir: Path = ROOT, cfg: dict | None = None) -> dict:
    """Inspect repo-local/global Git commit author, remote owner, gh account, dirty files, and last commit."""
    cfg = load_config() if cfg is None else cfg
    git_bin = _find_git_bin()
    info = {
        "is_git_repo": (repo_dir / ".git").is_dir() and bool(git_bin),
        "git_bin": git_bin or "",
        "local_name": "",
        "local_email": "",
        "effective_name": "",
        "effective_email": "",
        "scope": "unset",
        "remote_url": "",
        "remote_owner": "",
        "gh_active_user": "",
        "expected_name": str(cfg.get("git_user_name") or "").strip(),
        "expected_email": str(cfg.get("git_user_email") or "").strip(),
        "last_hash": "",
        "last_author_name": "",
        "last_author_email": "",
        "last_subject": "",
        "last_when": "",
        "dirty_count": 0,
        "unpushed_count": 0,
        "mismatch_reasons": [],
    }
    if not info["is_git_repo"]:
        return info

    def _git_out(args: list[str]) -> str:
        try:
            res = _run_git(git_bin, args, repo_dir, timeout=5)
            return res.stdout.strip() if res.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    info["local_name"] = _git_out(["config", "--local", "--get", "user.name"])
    info["local_email"] = _git_out(["config", "--local", "--get", "user.email"])
    info["effective_name"] = _git_out(["config", "--get", "user.name"])
    info["effective_email"] = _git_out(["config", "--get", "user.email"])
    if info["local_name"] and info["local_email"]:
        info["scope"] = "local"
    elif info["effective_name"] or info["effective_email"]:
        info["scope"] = "global"

    remote_url = _git_out(["config", "--get", "remote.origin.url"])
    info["remote_url"] = remote_url
    owner_match = re.search(r"github\.com[:/]([^/]+)/", remote_url, re.IGNORECASE)
    if owner_match:
        info["remote_owner"] = owner_match.group(1)

    last_raw = _git_out(["log", "-1", "--format=%h|%an|%ae|%ar|%s"])
    if last_raw and "|" in last_raw:
        parts = last_raw.split("|", 4)
        if len(parts) == 5:
            (
                info["last_hash"],
                info["last_author_name"],
                info["last_author_email"],
                info["last_when"],
                info["last_subject"],
            ) = parts

    porcelain = _git_out(["status", "--porcelain"])
    if porcelain:
        info["dirty_count"] = len([line for line in porcelain.splitlines() if line.strip()])

    unpushed_raw = _git_out(["rev-list", "--count", "@{u}..HEAD"])
    if unpushed_raw.isdigit():
        info["unpushed_count"] = int(unpushed_raw)

    if shutil.which("gh"):
        try:
            gr = subprocess.run(
                ["gh", "auth", "status"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            txt = (gr.stdout or "") + "\n" + (gr.stderr or "")
            cur_acc = ""
            for line in txt.splitlines():
                acc_match = re.search(r"Logged in to github\.com account (\S+)", line)
                if acc_match:
                    cur_acc = acc_match.group(1)
                if "Active account: true" in line and cur_acc:
                    info["gh_active_user"] = cur_acc
                    break
        except (OSError, subprocess.TimeoutExpired):
            pass

    reasons = []
    if not info["effective_name"] or not info["effective_email"]:
        reasons.append("Chưa cấu hình user.name / user.email")
    if info["expected_name"] and info["effective_name"] != info["expected_name"]:
        reasons.append(f"user.name hiện tại '{info['effective_name']}' != '{info['expected_name']}' (config)")
    if info["expected_email"] and info["effective_email"] != info["expected_email"]:
        reasons.append(f"user.email hiện tại '{info['effective_email']}' != '{info['expected_email']}' (config)")
    if (
        not info["expected_name"]
        and info["scope"] != "local"
        and info["remote_owner"]
        and info["effective_name"]
        and info["effective_name"].lower() != info["remote_owner"].lower()
    ):
        reasons.append(f"Đang dùng global '{info['effective_name']}' khác owner remote '{info['remote_owner']}'")
    if (
        info["gh_active_user"]
        and info["remote_owner"]
        and info["gh_active_user"].lower() != info["remote_owner"].lower()
    ):
        reasons.append(f"gh CLI đang active '{info['gh_active_user']}' khác owner remote '{info['remote_owner']}'")
    info["mismatch_reasons"] = reasons
    return info


def set_repo_git_identity(name: str, email: str, repo_dir: Path = ROOT, save_to_cfg: bool = True) -> None:
    """Apply repo-local git user.name and user.email and optionally persist to config.json."""
    git_bin = _find_git_bin()
    if not git_bin:
        raise RuntimeError("Không tìm thấy git executable.")
    name = (name or "").strip()
    email = (email or "").strip()
    if name:
        subprocess.run([git_bin, "config", "--local", "user.name", name], cwd=str(repo_dir), check=True)
    if email:
        subprocess.run([git_bin, "config", "--local", "user.email", email], cwd=str(repo_dir), check=True)
    if save_to_cfg:
        cfg = load_config()
        if name:
            cfg["git_user_name"] = name
        if email:
            cfg["git_user_email"] = email
        save_config(cfg)


def unset_repo_git_identity(repo_dir: Path = ROOT, clear_cfg: bool = True) -> None:
    """Remove repo-local user.name/user.email so git falls back to global config."""
    git_bin = _find_git_bin()
    if git_bin and (repo_dir / ".git").is_dir():
        for key in ("user.name", "user.email"):
            subprocess.run([git_bin, "config", "--local", "--unset-all", key], cwd=str(repo_dir),
                           capture_output=True, text=True)
    if clear_cfg:
        cfg = load_config()
        removed = False
        for key in ("git_user_name", "git_user_email"):
            if key in cfg:
                cfg.pop(key, None)
                removed = True
        if removed:
            save_config(cfg)


def get_known_commit_authors(repo_dir: Path = ROOT, limit: int = 10) -> list[tuple[str, str]]:
    """Return unique (name, email) pairs seen in recent commits."""
    git_bin = _find_git_bin()
    if not git_bin or not (repo_dir / ".git").is_dir():
        return []
    try:
        res = _run_git(git_bin, ["log", f"-n{max(limit * 5, 20)}", "--format=%an|%ae"], repo_dir, timeout=5)
        if res.returncode != 0:
            return []
        seen: list[tuple[str, str]] = []
        for line in res.stdout.splitlines():
            if "|" not in line:
                continue
            name, email = (part.strip() for part in line.split("|", 1))
            if (name or email) and (name, email) not in seen:
                seen.append((name, email))
            if len(seen) >= limit:
                break
        return seen
    except (OSError, subprocess.TimeoutExpired):
        return []


def switch_gh_account(username: str, repo_dir: Path = ROOT) -> tuple[bool, str]:
    """Switch active GitHub CLI account via `gh auth switch --user`."""
    if not shutil.which("gh"):
        return False, "Không tìm thấy `gh` CLI trên máy."
    username = (username or "").strip()
    if not username:
        return False, "Tên tài khoản GitHub không được để trống."
    res = subprocess.run(["gh", "auth", "switch", "--user", username], cwd=str(repo_dir),
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode == 0:
        return True, f"✔ Đã chuyển gh CLI sang tài khoản {username}."
    return False, res.stderr.strip() or res.stdout.strip() or "gh auth switch thất bại."


def _render_identity_panel(info: dict) -> None:
    try:
        from rich import box
        from rich.console import Console
        from rich.table import Table
        tbl = Table(box=box.ROUNDED, title="[bold cyan]Danh Tính Git Commit Hiện Tại[/]")
        tbl.add_column("Mục", style="cyan", width=24)
        tbl.add_column("Giá trị", style="white")
        eff = f"{info['effective_name'] or '(unset)'} <{info['effective_email'] or '(unset)'}> ({info['scope']})"
        loc = f"{info['local_name'] or '(chưa đặt)'} <{info['local_email'] or '(chưa đặt)'}>"
        exp = f"{info['expected_name'] or '-'} <{info['expected_email'] or '-'}>"
        tbl.add_row("Đang áp dụng (effective)", eff)
        tbl.add_row("Khóa riêng repo (--local)", loc)
        tbl.add_row("Lưu trong config.json", exp)
        tbl.add_row("Remote / gh CLI", f"owner={info['remote_owner'] or '-'} | gh={info['gh_active_user'] or '-'}")
        if info["last_hash"]:
            tbl.add_row("Commit gần nhất", f"{info['last_hash']} · {info['last_author_name']} <{info['last_author_email']}> ({info['last_when']})")
        if info["mismatch_reasons"]:
            tbl.add_row("Cảnh báo", "[red]" + "; ".join(info["mismatch_reasons"]) + "[/]")
        Console().print(tbl)
    except ImportError:
        print("=== DANH TÍNH GIT COMMIT ===")
        print(f"Effective : {info['effective_name'] or '(unset)'} <{info['effective_email'] or '(unset)'}> ({info['scope']})")
        print(f"Local     : {info['local_name'] or '(chưa đặt)'} <{info['local_email'] or '(chưa đặt)'}>")
        print(f"Remote/gh : owner={info['remote_owner'] or '-'} | gh={info['gh_active_user'] or '-'}")
        if info["last_hash"]:
            print(f"Last      : {info['last_hash']} · {info['last_author_name']} <{info['last_author_email']}>")


def manage_git_identity(repo_dir: Path = ROOT, interactive: bool = True) -> dict:
    """View and interactively change Git commit author (--local/config), gh account, or sync."""
    info = get_git_identity_info(repo_dir, load_config())
    if not info["is_git_repo"]:
        print("Thư mục này không phải Git repository hoặc chưa có git CLI.")
        return info

    _render_identity_panel(info)
    if not interactive:
        return info

    try:
        from rich.prompt import Prompt
        has_rich = True
    except ImportError:
        has_rich = False

    def _ask(label: str, default: str = "") -> str:
        if has_rich:
            return Prompt.ask(label, default=default).strip() if default else Prompt.ask(label).strip()
        suffix = f" [{default}]" if default else ""
        val = input(f"{label}{suffix}: ").strip()
        return val or default

    while True:
        print("\nThao tác danh tính Git:")
        print("  1. Đổi & khóa Author commit (--local + config.json)")
        print("  2. Chọn nhanh từ Author đã từng commit trong lịch sử")
        print("  3. Chuyển tài khoản gh CLI (gh auth switch)")
        print("  4. Xóa khóa --local (quay về dùng git global)")
        print("  5. Commit & đồng bộ lên GitHub (sync)")
        print("  0. Quay lại")
        choice = _ask("Chọn thao tác", default="0")

        if choice == "0":
            return get_git_identity_info(repo_dir, load_config())
        if choice == "1":
            cur = get_git_identity_info(repo_dir, load_config())
            sug_name = cur["effective_name"] or cur["remote_owner"] or ""
            sug_email = cur["effective_email"] or ""
            new_name = _ask("Nhập Git user.name", default=sug_name)
            new_email = _ask("Nhập Git user.email", default=sug_email)
            if not new_name or not new_email:
                print("✘ Tên và email không được để trống.")
                continue
            set_repo_git_identity(new_name, new_email, repo_dir=repo_dir, save_to_cfg=True)
            print(f"✔ Đã cập nhật & khóa --local: {new_name} <{new_email}>")
            info = get_git_identity_info(repo_dir, load_config())
            _render_identity_panel(info)
        elif choice == "2":
            authors = get_known_commit_authors(repo_dir)
            if not authors:
                print("Chưa có lịch sử commit nào để chọn.")
                continue
            for idx, (aname, aemail) in enumerate(authors, 1):
                print(f"  [{idx}] {aname} <{aemail}>")
            pick = _ask("Nhập số thứ tự (0 để hủy)", default="1")
            if not pick.isdigit() or int(pick) <= 0 or int(pick) > len(authors):
                continue
            aname, aemail = authors[int(pick) - 1]
            set_repo_git_identity(aname, aemail, repo_dir=repo_dir, save_to_cfg=True)
            print(f"✔ Đã chọn & khóa --local: {aname} <{aemail}>")
            info = get_git_identity_info(repo_dir, load_config())
            _render_identity_panel(info)
        elif choice == "3":
            cur = get_git_identity_info(repo_dir, load_config())
            target_user = _ask("Nhập GitHub username để switch gh", default=cur["remote_owner"] or cur["gh_active_user"] or "")
            ok, msg = switch_gh_account(target_user, repo_dir=repo_dir)
            print(msg)
            if ok:
                info = get_git_identity_info(repo_dir, load_config())
                _render_identity_panel(info)
        elif choice == "4":
            unset_repo_git_identity(repo_dir=repo_dir, clear_cfg=True)
            print("✔ Đã xóa cấu hình --local & cache config.json (dùng lại git global).")
            info = get_git_identity_info(repo_dir, load_config())
            _render_identity_panel(info)
        elif choice == "5":
            sync_github_repo(repo_dir=repo_dir, interactive=True)
            info = get_git_identity_info(repo_dir, load_config())
        else:
            print("Lựa chọn không hợp lệ (0-5).")


def verify_or_choose_git_identity(repo_dir: Path = ROOT, cfg: dict | None = None, interactive: bool = True) -> bool:
    """Verify commit author before committing; allow locking --local identity or switching gh."""
    cfg = load_config() if cfg is None else cfg
    info = get_git_identity_info(repo_dir, cfg)
    if not info["is_git_repo"]:
        return True

    cur_id = f"{info['effective_name'] or '(unset)'} <{info['effective_email'] or '(unset)'}> ({info['scope']})"
    gh_note = f" | gh={info['gh_active_user']}" if info["gh_active_user"] else ""

    try:
        from rich import box
        from rich.console import Console
        from rich.prompt import Prompt
        from rich.table import Table
        console = Console()
        has_rich = True
    except ImportError:
        console = None
        has_rich = False

    if not info["mismatch_reasons"]:
        msg = f"Danh tính commit: {cur_id}{gh_note}"
        if has_rich:
            console.print(f"[dim]Danh tính commit:[/] [bold green]{cur_id}[/]{gh_note}")
        else:
            print(msg)
        return True

    if has_rich:
        tbl = Table(box=box.ROUNDED, title="[bold yellow]⚠ Phát Hiện Lệch Danh Tính Git Commit[/]")
        tbl.add_column("Mục", style="cyan", width=22)
        tbl.add_column("Hiện tại (đang áp dụng)", style="yellow")
        tbl.add_column("Mong đợi / Remote", style="green")
        tbl.add_row("Author (user.name)", f"{info['effective_name'] or '(trống)'} ({info['scope']})", info["expected_name"] or info["remote_owner"] or "-")
        tbl.add_row("Email (user.email)", info["effective_email"] or "(trống)", info["expected_email"] or "(chưa đặt)")
        tbl.add_row("GitHub Remote / gh", info["gh_active_user"] or "-", info["remote_owner"] or "-")
        tbl.add_row("Lý do cảnh báo", "[red]" + "; ".join(info["mismatch_reasons"]) + "[/]", "Nên khóa --local cho repo")
        console.print(tbl)
    else:
        print("⚠ Phát hiện lệch danh tính Git commit:", "; ".join(info["mismatch_reasons"]))

    if not interactive:
        return True

    sug_name = info["expected_name"] or info["remote_owner"] or info["effective_name"]
    sug_email = info["expected_email"] or info["effective_email"]
    can_switch_gh = bool(info["gh_active_user"] and info["remote_owner"] and info["gh_active_user"].lower() != info["remote_owner"].lower())

    print("  1: Khóa danh tính --local theo config/gợi ý")
    print("  2: Nhập danh tính mới (user.name & user.email)")
    print(f"  3: Giữ nguyên danh tính hiện tại ({cur_id})")
    if can_switch_gh:
        print(f"  4: Chuyển gh CLI sang {info['remote_owner']}")
    print("  0: Hủy commit/sync")

    valid = ["0", "1", "2", "3"] + (["4"] if can_switch_gh else [])
    choice = (Prompt.ask("Chọn cách xử lý danh tính", choices=valid, default="1") if has_rich else input("Chọn (1/2/3/0): ")).strip()

    if choice == "0":
        print("Đã hủy commit/sync.")
        return False
    if choice == "1" and info["expected_name"] and info["expected_email"]:
        set_repo_git_identity(info["expected_name"], info["expected_email"], repo_dir=repo_dir, save_to_cfg=False)
        print(f"✔ Đã khóa danh tính --local: {info['expected_name']} <{info['expected_email']}>")
        return True
    if choice in ("1", "2"):
        new_name = (Prompt.ask("Nhập Git user.name cho repo này", default=sug_name or "") if has_rich else input(f"user.name [{sug_name}]: ") or sug_name).strip()
        new_email = (Prompt.ask("Nhập Git user.email cho repo này", default=sug_email or "") if has_rich else input(f"user.email [{sug_email}]: ") or sug_email).strip()
        if not new_name or not new_email:
            print("✘ Tên hoặc email trống — đã hủy commit.")
            return False
        set_repo_git_identity(new_name, new_email, repo_dir=repo_dir, save_to_cfg=True)
        print(f"✔ Đã lưu & khóa danh tính --local: {new_name} <{new_email}>")
        return True
    if choice == "4" and can_switch_gh:
        sw = subprocess.run(["gh", "auth", "switch", "--user", info["remote_owner"]], cwd=str(repo_dir), capture_output=True, text=True)
        if sw.returncode == 0:
            print(f"✔ Đã chuyển gh sang tài khoản {info['remote_owner']}.")
        else:
            print(f"✘ Không thể switch gh: {sw.stderr.strip() or sw.stdout.strip()}")
        return verify_or_choose_git_identity(repo_dir=repo_dir, cfg=load_config(), interactive=True)
    return True


def sync_github_repo(reason: str = "manual sync from CLI", repo_dir: Path = ROOT,
                     interactive: bool = True, auto_message: bool = False) -> bool:
    """Verify commit author, stage changes (.gitignore-aware), commit, and push to origin."""
    git_bin = _find_git_bin()
    if not git_bin or not (repo_dir / ".git").is_dir():
        print("Không tìm thấy Git repository hoặc git CLI.")
        return False

    cfg = load_config()
    info = get_git_identity_info(repo_dir, cfg)
    if info["dirty_count"] == 0 and info["unpushed_count"] == 0:
        id_lbl = f" ({info['effective_name']} <{info['effective_email']}> [{info['scope']}])" if info["effective_name"] else ""
        print(f"✔ Mã nguồn trên máy và GitHub đã đồng bộ!{id_lbl}")
        return True

    if info["dirty_count"] > 0:
        if not verify_or_choose_git_identity(repo_dir=repo_dir, cfg=cfg, interactive=interactive):
            return False
        add_res = _run_git(git_bin, ["add", "."], repo_dir, timeout=30)
        if add_res.returncode:
            print(f"✘ git add thất bại: {add_res.stderr.strip() or add_res.stdout.strip()}")
            return False
        commit_msg = reason
        if interactive and not auto_message:
            try:
                from rich.prompt import Prompt
                commit_msg = Prompt.ask("Commit message", default=reason).strip() or reason
            except ImportError:
                raw = input(f"Commit message [{reason}]: ").strip()
                commit_msg = raw or reason
        cm_res = _run_git(git_bin, ["commit", "-m", commit_msg], repo_dir, timeout=30)
        if cm_res.returncode and "nothing to commit" not in (cm_res.stdout + cm_res.stderr).lower():
            print(f"✘ git commit thất bại: {cm_res.stderr.strip() or cm_res.stdout.strip()}")
            return False

    push_res = _run_git(git_bin, ["push"], repo_dir, timeout=60)
    if push_res.returncode == 0:
        after = get_git_identity_info(repo_dir, load_config())
        print(f"✔ Đã đồng bộ lên GitHub bởi {after['effective_name']} <{after['effective_email']}> (commit {after['last_hash']})!")
        return True
    err = push_res.stderr.strip() or push_res.stdout.strip()
    print(f"⚠ Lưu ý git push: {err}")
    return False


def auto_sync_github(reason: str = "pipeline sync", repo_dir: Path = ROOT,
                     interactive: bool | None = None) -> bool:
    """Automatically verify identity, commit, and push if auto_sync_github is enabled."""
    cfg = load_config()
    if not bool(cfg.get("auto_sync_github", True)):
        print("Auto-sync GitHub đang tắt trong config.json (bỏ qua).")
        return True
    is_interactive = sys.stdin.isatty() if interactive is None else interactive
    try:
        return sync_github_repo(
            reason=f"Auto-sync: {reason}",
            repo_dir=repo_dir,
            interactive=is_interactive,
            auto_message=True,
        )
    except Exception as error:
        print(f"⚠ Auto-sync GitHub bỏ qua do lỗi tạm thời: {error}")
        return False
