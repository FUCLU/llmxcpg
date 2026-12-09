"""Git commit identity inspection, local author locking, and GitHub sync for LLMxCPG."""
import contextlib
from datetime import datetime
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time

from src.kaggle_bridge import ROOT, load_config, save_config


def _find_git_bin() -> str | None:
    """Return a working git executable path (handles Windows MSYS fallback)."""
    candidates = []
    for win_path in (
        r"C:\Program Files\Git\cmd\git.exe",
        r"C:\Program Files (x86)\Git\cmd\git.exe",
        r"C:\Program Files\Git\bin\git.exe",
    ):
        if Path(win_path).is_file():
            candidates.append(win_path)
    which_git = shutil.which("git")
    if which_git and which_git not in candidates:
        candidates.append(which_git)
    for candidate in candidates:
        try:
            probe = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=5)
            if probe.returncode == 0:
                return candidate
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def _run_git(
    git_bin: str,
    args: list[str],
    repo_dir: Path,
    timeout: int = 10,
    non_interactive: bool = False,
) -> subprocess.CompletedProcess:
    import os
    env = None
    if non_interactive:
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GCM_INTERACTIVE"] = "never"
    prefix = ["-c", "core.filemode=false"] if (os.name == "nt" or str(repo_dir).startswith("/mnt/")) else []
    return subprocess.run(
        [git_bin, *prefix, *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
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

    porcelain = _git_out(["status", "--porcelain", "-uall"])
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


def _print_git_sync_legend(context: str = "push_check") -> None:
    """Print concise Vietnamese Git guidance explaining fetch/rebase/merge/stash/abort/reset."""
    if context == "push_check":
        notes = [
            "Chú giải nhanh trước khi Push:",
            "  • Fetch         : Tải thông tin mới về xem trước, KHÔNG sửa file trên máy.",
            "  • Pull --rebase : (Khuyên dùng) Kéo code mới làm nền rồi xếp code bạn lên trên.",
            "  • Pull / Merge  : Kéo code mới và tạo thêm 1 commit gộp 2 bên lại.",
            "  • Vẫn Push      : Chỉ chạy nếu remote chưa đi trước (nếu trễ sẽ bị từ chối).",
            "  Thuật ngữ cứu hộ khi lỗi / conflict:",
            "    - --abort          : Hủy pull/rebase đang dở, giữ nguyên code trên máy.",
            "    - git reset (mềm)  : Rút khỏi hàng chờ commit, KHÔNG mất code vừa sửa.",
            "    - git reset --hard : XÓA SẠCH sửa đổi trên máy để ép giống y hệt GitHub.",
        ]
    else:
        notes = [
            "Chú giải nhanh đồng bộ code mới:",
            "  • Fetch         : Xem trước commit/file đổi trên GitHub, KHÔNG đụng file máy.",
            "  • Pull --rebase : Đưa code GitHub về làm gốc rồi xếp commit bạn lên trên (thẳng đẹp).",
            "  • Merge / Pull  : Giữ 2 nhánh song song và tạo thêm 1 commit gộp lại.",
            "  An toàn dữ liệu & cứu hộ:",
            "    - git stash        : Cất tạm file đang sửa sang ngăn riêng rồi tự trả lại.",
            "    - --abort          : Quay xe an toàn khi gặp conflict (không mất code).",
            "    - git reset (mềm)  : Bỏ khỏi hàng chờ commit, giữ nguyên code đã sửa.",
            "    - git reset --hard : XÓA SẠCH mọi sửa đổi cục bộ để ép quay về 1 commit cũ.",
        ]
    print("\n" + "\n".join(notes))


def _pre_push_remote_check(repo_dir: Path, interactive: bool) -> bool:
    """Display local pending changes and check remote commits/branches before pushing.

    Returns True to proceed with commit/push, False to cancel.
    """
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.prompt import Prompt
        console = Console()
        has_rich = True
    except ImportError:
        console = None
        has_rich = False

    if has_rich:
        with console.status("[dim]Đang kiểm tra thay đổi cục bộ & trạng thái remote trước khi push...[/]", spinner="dots"):
            st = inspect_remote_status(repo_dir=repo_dir, timeout=10)
    else:
        st = inspect_remote_status(repo_dir=repo_dir, timeout=10)

    if not st["is_git_repo"] or not st["remote_url"]:
        return True

    remote_label = st["upstream"] or f"{st['remote_name']}/{st['branch']}"
    lines = [f"Nhánh hiện tại: {st['branch']} -> {remote_label}"]
    if st["dirty_files"]:
        lines.append(f"• File chưa commit trên máy ({st['dirty_count']}):")
        for f_line in st["dirty_files"][:8]:
            lines.append(f"    {f_line}")
        if st["dirty_count"] > 8:
            lines.append(f"    ... và {st['dirty_count'] - 8} file khác")
    if st["unpushed_commits"]:
        lines.append(f"• Commit trên máy chưa push ({st['ahead']}):")
        for c_line in st["unpushed_commits"][:5]:
            lines.append(f"    ↑ {c_line}")
        if st["ahead"] > 5:
            lines.append(f"    ... và {st['ahead'] - 5} commit khác")

    if st["remote_reachable"]:
        if st["has_update"]:
            lines.append(f"• Remote ({remote_label}): ⚠ CÓ CODE MỚI chưa kéo về (remote={st['remote_sha'][:7] or '-'}).")
        else:
            lines.append(f"• Remote ({remote_label}): ✔ Không có commit mới.")
        if st["new_remote_branches"]:
            lines.append(f"• Nhánh mới trên remote chưa có trên máy: {', '.join(st['new_remote_branches'][:8])}")
        else:
            lines.append("• Nhánh mới trên remote: Không có.")
    else:
        lines.append(f"• Remote: ⚠ Không kiểm tra được ({st['error'] or 'offline/timeout'}).")

    if has_rich:
        border = "yellow" if (st["has_update"] or st["new_remote_branches"]) else "cyan"
        console.print(Panel("\n".join(lines), title="[bold cyan]Kiểm Tra Trước Khi Push Lên Remote[/]", border_style=border, box=box.ROUNDED))
    else:
        print("\n=== KIỂM TRA TRƯỚC KHI PUSH ===")
        print("\n".join(lines))

    if not interactive:
        return True

    git_bin = st["git_bin"]
    while st["has_update"] or st["new_remote_branches"]:
        _print_git_sync_legend("push_check")
        print("\nPhát hiện cập nhật/nhánh mới trên remote — chọn hướng xử lý trước khi push:")
        print("  1. Fetch (git fetch --prune — chỉ xem trước commit/nhánh mới, chưa đổi file trên máy)")
        print("  2. Pull --rebase (kéo code mới về, xếp thay đổi của bạn lên trên rồi Push — Khuyên dùng)")
        print("  3. Pull / Merge (--no-rebase — tạo 1 commit gộp rồi Push)")
        print("  4. Vẫn Push (chỉ thành công nếu remote không có commit mới hơn bạn)")
        print("  0. Hủy thao tác push (toàn bộ thay đổi trên máy giữ nguyên)")
        if has_rich:
            pick = Prompt.ask("Chọn hướng xử lý", choices=["0", "1", "2", "3", "4"], default="2" if st["has_update"] else "1").strip()
        else:
            default_pick = "2" if st["has_update"] else "1"
            raw = input(f"Chọn hướng xử lý (0-4) [{default_pick}]: ").strip()
            pick = raw if raw in ("0", "1", "2", "3", "4") else default_pick

        if pick == "0":
            print("Đã hủy push.")
            return False
        if pick == "1":
            _execute_remote_sync_action(git_bin, repo_dir, st, "fetch")
            st = inspect_remote_status(repo_dir=repo_dir, timeout=10)
            continue
        if pick == "2":
            return _execute_remote_sync_action(git_bin, repo_dir, st, "rebase")
        if pick == "3":
            return _execute_remote_sync_action(git_bin, repo_dir, st, "pull")
        if pick == "4":
            return True
    return True


def sync_github_repo(reason: str = "manual sync from CLI", repo_dir: Path = ROOT,
                     interactive: bool = True, auto_message: bool = False,
                     check_remote: bool = True) -> bool:
    """Verify commit identity, check remote updates/branches, stage changes, commit, and push to origin."""
    git_bin = _find_git_bin()
    if not git_bin or not (repo_dir / ".git").is_dir():
        print("Không tìm thấy Git repository hoặc git CLI.")
        return False

    cfg = load_config()
    info = get_git_identity_info(repo_dir, cfg)
    if info["dirty_count"] == 0 and info["unpushed_count"] == 0:
        id_lbl = f" ({info['effective_name']} <{info['effective_email']}> [{info['scope']}])" if info["effective_name"] else ""
        print(f"✔ Trên máy không có thay đổi/commit nào chưa push.{id_lbl}")
        if check_remote and interactive:
            check_remote_updates(repo_dir=repo_dir, interactive=True, show_uptodate=True, timeout=10, allow_manual_fetch_fallback=True)
        return True

    if check_remote and interactive:
        if not _pre_push_remote_check(repo_dir, interactive=True):
            return False
        info = get_git_identity_info(repo_dir, cfg)
        if info["dirty_count"] == 0 and info["unpushed_count"] == 0:
            print("✔ Mã nguồn đã đồng bộ với GitHub.")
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
                commit_msg = Prompt.ask("Commit message (gõ '0' để hủy — chỉ rút khỏi hàng chờ, code vẫn giữ nguyên)", default=reason).strip() or reason
            except ImportError:
                raw = input(f"Commit message [{reason}] (gõ '0' để hủy — code vẫn giữ nguyên): ").strip()
                commit_msg = raw or reason
            if commit_msg.lower() in ("0", "back", "b", "cancel", "huy"):
                _run_git(git_bin, ["reset"], repo_dir, timeout=15)
                print("Đã hủy commit/push (git reset mềm: toàn bộ file bạn vừa sửa trên máy vẫn còn nguyên).")
                return False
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
    print("  Gợi ý: Nếu báo 'non-fast-forward' / 'rejected', nghĩa là GitHub vừa có commit mới hơn. Hãy chạy lại '11' (sync) và chọn '2 (Pull --rebase)'.")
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
            check_remote=False,
        )
    except Exception as error:
        print(f"⚠ Auto-sync GitHub bỏ qua do lỗi tạm thời: {error}")
        return False


def _refresh_ahead_behind(git_bin: str, repo_dir: Path, status: dict) -> None:
    """Refresh ahead/behind/dirty counts and incoming commit list relative to upstream."""
    def _out(args: list[str]) -> str:
        try:
            r = _run_git(git_bin, args, repo_dir, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    status["head_sha"] = _out(["rev-parse", "HEAD"])
    tracking_ref = status.get("upstream") or (
        f"{status['remote_name']}/{status['branch']}"
        if status.get("remote_name") and status.get("branch")
        else ""
    )
    status["tracking_sha"] = _out(["rev-parse", tracking_ref]) if tracking_ref else ""

    porcelain = _out(["status", "--porcelain", "-uall"])
    dirty_files = [ln.strip() for ln in porcelain.splitlines() if ln.strip()] if porcelain else []
    status["dirty_files"] = dirty_files
    status["dirty_count"] = len(dirty_files)

    ahead, behind = 0, 0
    if tracking_ref and status["tracking_sha"]:
        lr = _out(["rev-list", "--left-right", "--count", f"HEAD...{tracking_ref}"])
        if lr and "\t" in lr:
            parts = lr.split("\t", 1)
            if parts[0].isdigit() and parts[1].isdigit():
                ahead, behind = int(parts[0]), int(parts[1])
    status["ahead"] = ahead
    status["behind"] = behind

    unpushed: list[str] = []
    if ahead > 0 and tracking_ref:
        up_raw = _out(["log", "--format=%h · %s (%ar)", f"{tracking_ref}..HEAD", "-n", "10"])
        if up_raw:
            unpushed = [ln.strip() for ln in up_raw.splitlines() if ln.strip()]
    status["unpushed_commits"] = unpushed

    incoming: list[str] = []
    if behind > 0 and tracking_ref:
        log_raw = _out(["log", "--format=%h · %an (%ar) · %s", f"HEAD..{tracking_ref}", "-n", "10"])
        if log_raw:
            incoming = [ln.strip() for ln in log_raw.splitlines() if ln.strip()]
    status["incoming_commits"] = incoming

    remote_branches = status.get("remote_branches") or {}
    if remote_branches:
        local_heads = set(_out(["for-each-ref", "--format=%(refname:short)", "refs/heads"]).splitlines())
        rem_prefix = f"{status.get('remote_name') or 'origin'}/"
        remote_tracked = {
            ref[len(rem_prefix):]
            for ref in _out(["for-each-ref", "--format=%(refname:short)", f"refs/remotes/{status.get('remote_name') or 'origin'}"]).splitlines()
            if ref.startswith(rem_prefix) and not ref.endswith("/HEAD")
        }
        known_branches = local_heads | remote_tracked
        status["new_remote_branches"] = sorted(b for b in remote_branches if b not in known_branches)
    else:
        status["new_remote_branches"] = []

    remote_sha = status.get("remote_sha", "")
    has_unfetched = bool(remote_sha and remote_sha != status["head_sha"] and remote_sha != status["tracking_sha"])
    status["has_unfetched"] = has_unfetched
    status["has_update"] = has_unfetched or behind > 0


def _ipv4_https_get(
    host: str,
    path: str,
    headers: dict[str, str] | None = None,
    timeout: int = 6,
) -> tuple[int, str] | None:
    """Issue an HTTPS GET forced over IPv4 to avoid WSL2 IPv6 stall timeouts."""

    class _IPv4HTTPSConnection(http.client.HTTPSConnection):
        def connect(self):
            infos = socket.getaddrinfo(self.host, self.port, socket.AF_INET, socket.SOCK_STREAM)
            last_err = None
            sock = None
            for family, socktype, proto, _, sockaddr in infos:
                try:
                    s = socket.socket(family, socktype, proto)
                    s.settimeout(self.timeout)
                    s.connect(sockaddr)
                    sock = s
                    break
                except OSError as exc:
                    last_err = exc
                    try:
                        s.close()
                    except OSError:
                        pass
            if sock is None:
                raise last_err or OSError("IPv4 connection failed")
            ctx = ssl.create_default_context()
            self.sock = ctx.wrap_socket(sock, server_hostname=self.host)

    conn = None
    try:
        conn = _IPv4HTTPSConnection(host, 443, timeout=timeout)
        conn.request("GET", path, headers=headers or {"User-Agent": "git/2.40", "Accept": "*/*"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="ignore")
        return resp.status, body
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _parse_github_slug(remote_url: str) -> str | None:
    """Extract 'owner/repo' from an HTTPS or SSH GitHub remote URL."""
    url = (remote_url or "").strip()
    m = re.match(r"^(?:https?://github\.com/|git@github\.com:)([^/]+/[^/]+?)(?:\.git)?/?$", url, re.IGNORECASE)
    return m.group(1) if m else None


def _github_ipv4_heads(remote_url: str, timeout: int = 6) -> dict[str, str] | None:
    """Query all GitHub Smart HTTP branch heads over IPv4 as a fallback when WSL2 IPv6 stalls git ls-remote."""
    m = re.match(r"^https?://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", (remote_url or "").strip(), re.IGNORECASE)
    if not m:
        return None
    res = _ipv4_https_get(
        "github.com",
        f"/{m.group(1)}.git/info/refs?service=git-upload-pack",
        headers={"User-Agent": "git/2.40", "Accept": "*/*"},
        timeout=timeout,
    )
    if not res or res[0] != 200:
        return None
    heads = {}
    for sha, br in re.findall(r"([0-9a-f]{40})\s+refs/heads/([^\s\x00]+)", res[1]):
        heads[br] = sha
    return heads or None


def _github_api_commit_summary(remote_url: str, sha: str, timeout: int = 4) -> tuple[str, str]:
    """Fetch (author, first-line commit message) from GitHub REST API for a pushed commit."""
    slug = _parse_github_slug(remote_url)
    if not slug or not re.fullmatch(r"[0-9a-f]{7,40}", (sha or "").lower()):
        return "", ""
    headers = {
        "User-Agent": "agy-cli-git-watcher",
        "Accept": "application/vnd.github+json",
    }
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
    res = _ipv4_https_get("api.github.com", f"/repos/{slug}/commits/{sha}", headers=headers, timeout=timeout)
    if not res or res[0] != 200:
        return "", ""
    try:
        data = json.loads(res[1])
    except ValueError:
        return "", ""
    commit_info = data.get("commit") or {}
    author_info = commit_info.get("author") or {}
    author = (
        author_info.get("name")
        or (data.get("author") or {}).get("login")
        or ""
    ).strip()
    msg_lines = (commit_info.get("message") or "").strip().splitlines()
    msg = msg_lines[0].strip() if msg_lines else ""
    if len(msg) > 80:
        msg = msg[:77] + "..."
    return author, msg


def _github_ipv4_head_sha(remote_url: str, target_branch: str, timeout: int = 6) -> str | None:
    """Return SHA for a single branch via IPv4 Smart HTTP fallback."""
    heads = _github_ipv4_heads(remote_url, timeout=timeout)
    return heads.get(target_branch) if heads else None


def inspect_remote_status(repo_dir: Path = ROOT, timeout: int = 10) -> dict:
    """Check whether the Git remote has new commits/branches not yet fetched or merged locally."""
    git_bin = _find_git_bin()
    status = {
        "is_git_repo": (repo_dir / ".git").is_dir() and bool(git_bin),
        "git_bin": git_bin or "",
        "branch": "",
        "detached": False,
        "remote_name": "",
        "remote_url": "",
        "upstream": "",
        "head_sha": "",
        "tracking_sha": "",
        "remote_sha": "",
        "remote_branches": {},
        "new_remote_branches": [],
        "remote_reachable": False,
        "error": "",
        "ahead": 0,
        "behind": 0,
        "has_unfetched": False,
        "has_update": False,
        "dirty_count": 0,
        "dirty_files": [],
        "unpushed_commits": [],
        "incoming_commits": [],
    }
    if not status["is_git_repo"]:
        return status

    def _out(args: list[str]) -> str:
        try:
            r = _run_git(git_bin, args, repo_dir, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    branch = _out(["symbolic-ref", "--short", "HEAD"])
    if not branch:
        status["detached"] = True
        return status
    status["branch"] = branch

    upstream = _out(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    if upstream and "/" in upstream:
        status["upstream"] = upstream
        status["remote_name"] = upstream.split("/", 1)[0]
    else:
        status["remote_name"] = "origin"
    status["remote_url"] = _out(["remote", "get-url", status["remote_name"]])
    if not status["remote_url"]:
        return status

    target_branch = upstream.split("/", 1)[1] if upstream and "/" in upstream else branch
    try:
        ls_res = _run_git(
            git_bin,
            ["ls-remote", "--heads", status["remote_name"]],
            repo_dir,
            timeout=timeout,
            non_interactive=True,
        )
        if ls_res.returncode == 0:
            status["remote_reachable"] = True
            for line in ls_res.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1].startswith("refs/heads/"):
                    b_name = parts[1][len("refs/heads/"):]
                    status["remote_branches"][b_name] = parts[0]
            status["remote_sha"] = status["remote_branches"].get(target_branch, "")
        else:
            status["error"] = (ls_res.stderr or ls_res.stdout or "ls-remote failed").strip().splitlines()[0]
    except subprocess.TimeoutExpired:
        status["error"] = f"timeout ({timeout}s)"
    except OSError as exc:
        status["error"] = str(exc)

    if not status["remote_reachable"]:
        ipv4_heads = _github_ipv4_heads(status["remote_url"], timeout=6)
        if ipv4_heads:
            status["remote_reachable"] = True
            status["remote_branches"] = ipv4_heads
            status["remote_sha"] = ipv4_heads.get(target_branch, "")
            status["error"] = ""

    _refresh_ahead_behind(git_bin, repo_dir, status)
    return status


def _render_remote_update_panel(status: dict) -> None:
    """Render concise summary of incoming remote commits."""
    remote_label = status["upstream"] or f"{status['remote_name']}/{status['branch']}"
    lines = [
        f"Nhánh hiện tại : {status['branch']} -> {remote_label}",
        f"Remote URL     : {status['remote_url']}",
        f"Commit trên máy: {status['head_sha'][:7] or '-'} | Remote: {(status['remote_sha'][:7] or status['tracking_sha'][:7] or '-')}",
    ]
    if status["has_unfetched"]:
        lines.append("• Remote có commit mới chưa fetch về máy.")
    if status["behind"] > 0:
        lines.append(f"• Nhánh hiện tại đang chậm hơn {remote_label} {status['behind']} commit.")
    if status["ahead"] > 0:
        lines.append(f"• Nhánh hiện tại cũng có {status['ahead']} commit chưa push (diverged).")
    if status["new_remote_branches"]:
        lines.append(f"• Có nhánh mới trên remote chưa có trên máy: {', '.join(status['new_remote_branches'][:8])}")
    if status["dirty_count"] > 0:
        lines.append(f"• Cảnh báo: Đang có {status['dirty_count']} file thay đổi chưa commit trên máy.")
    if status["incoming_commits"]:
        lines.append("\nCommit mới từ remote:")
        for item in status["incoming_commits"][:8]:
            lines.append(f"  + {item}")
        if status["behind"] > len(status["incoming_commits"][:8]):
            lines.append(f"  ... và {status['behind'] - 8} commit khác")

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel(
            "\n".join(lines),
            title="[bold yellow]Phát Hiện Code Mới Trên Remote[/]",
            border_style="yellow",
            box=box.ROUNDED,
        ))
    except ImportError:
        print("\n=== PHÁT HIỆN CODE MỚI TRÊN REMOTE ===")
        print("\n".join(lines))


def _execute_remote_sync_action(git_bin: str, repo_dir: Path, status: dict, action: str) -> bool:
    """Execute fetch, merge, pull, or pull --rebase with safe dirty-tree handling."""
    remote_name = status["remote_name"] or "origin"
    target_branch = (
        status["upstream"].split("/", 1)[1]
        if status.get("upstream") and "/" in status["upstream"]
        else status["branch"]
    )
    merge_target = status["upstream"] or f"{remote_name}/{target_branch}"

    try:
        from rich.prompt import Prompt
        has_rich = True
    except ImportError:
        has_rich = False

    def _ask(label: str, choices: list[str], default: str) -> str:
        if has_rich:
            return Prompt.ask(label, choices=choices, default=default).strip()
        raw = input(f"{label} ({'/'.join(choices)}) [{default}]: ").strip()
        return raw if raw in choices else default

    if action == "fetch":
        print(f"Đang fetch từ {remote_name}...")
        res = _run_git(git_bin, ["fetch", "--prune", remote_name], repo_dir, timeout=60)
        if res.returncode != 0:
            print(f"✘ git fetch thất bại: {res.stderr.strip() or res.stdout.strip()}")
            return False
        _refresh_ahead_behind(git_bin, repo_dir, status)
        print("✔ Đã fetch metadata/commit mới từ remote.")
        if status["incoming_commits"]:
            print("Danh sách commit mới:")
            for item in status["incoming_commits"]:
                print(f"  + {item}")
            diff_stat = _run_git(git_bin, ["diff", "--stat", f"HEAD..{merge_target}"], repo_dir, timeout=15)
            if diff_stat.returncode == 0 and diff_stat.stdout.strip():
                print("\nThay đổi dự kiến:")
                print(diff_stat.stdout.strip())
        return True

    # For merge / pull / rebase, check dirty working tree first.
    _refresh_ahead_behind(git_bin, repo_dir, status)
    stashed = False
    if status["dirty_count"] > 0:
        print(f"⚠ Phát hiện {status['dirty_count']} file đang sửa chưa commit trên máy.")
        print("  (git stash = cất tạm code bạn đang sửa vào ngăn riêng, kéo xong tự trả lại — không mất code.)")
        print("  1: Tự động git stash -> đồng bộ -> git stash pop (khuyên dùng)")
        print("  2: Chạy trực tiếp không stash (dừng nếu trùng file đang sửa)")
        print("  0: Hủy thao tác đồng bộ")
        dirty_choice = _ask("Chọn cách xử lý file đang sửa", ["0", "1", "2"], "1")
        if dirty_choice == "0":
            print("Đã hủy đồng bộ.")
            return False
        if dirty_choice == "1":
            st_res = _run_git(
                git_bin,
                ["stash", "push", "-u", "-m", "auto-stash before remote sync"],
                repo_dir,
                timeout=30,
            )
            if st_res.returncode != 0:
                print(f"✘ git stash thất bại: {st_res.stderr.strip() or st_res.stdout.strip()}")
                return False
            stashed = "no local changes to save" not in (st_res.stdout + st_res.stderr).lower()
            if stashed:
                print("✔ Đã tạm cất thay đổi cục bộ vào stash.")

    old_head = status["head_sha"]
    if action == "merge":
        if status["has_unfetched"] or not status["tracking_sha"]:
            f_res = _run_git(git_bin, ["fetch", remote_name], repo_dir, timeout=60)
            if f_res.returncode != 0:
                print(f"✘ git fetch thất bại: {f_res.stderr.strip() or f_res.stdout.strip()}")
                if stashed:
                    _run_git(git_bin, ["stash", "pop"], repo_dir, timeout=30)
                return False
        sync_res = _run_git(git_bin, ["merge", merge_target], repo_dir, timeout=60)
    elif action == "pull":
        sync_res = _run_git(git_bin, ["pull", "--no-rebase", remote_name, target_branch], repo_dir, timeout=60)
    elif action == "rebase":
        sync_res = _run_git(git_bin, ["pull", "--rebase", remote_name, target_branch], repo_dir, timeout=60)
    else:
        return False

    if sync_res.returncode != 0:
        err = (sync_res.stderr or sync_res.stdout).strip()
        print(f"✘ {action} gặp lỗi/xung đột:\n{err}")
        conf_res = _run_git(git_bin, ["diff", "--name-only", "--diff-filter=U"], repo_dir, timeout=10)
        has_conflicts = bool(conf_res.returncode == 0 and conf_res.stdout.strip())
        if has_conflicts:
            print("Các file đang bị trùng sửa (conflict):")
            for f in conf_res.stdout.splitlines():
                print(f"  - {f}")
            abort_cmd = "git rebase --abort" if action == "rebase" else "git merge --abort"
            cont_cmd = "git rebase --continue" if action == "rebase" else "git commit"
            print("\nHướng dẫn xử lý conflict:")
            print("  • Cách 1 — Sửa conflict rồi chạy tiếp:")
            print("      1. Mở file trên, chọn code giữ lại (xóa <<<<<<< / ======= / >>>>>>>) rồi lưu.")
            print(f"      2. Chạy: git add .  tiếp theo  {cont_cmd}")
            print("  • Cách 2 — Hoàn tác an toàn (KHÔNG mất code):")
            print(f"      Chạy: {abort_cmd}  (quay về nguyên trạng trước lúc đồng bộ)")
            print("  • Cách 3 — Bỏ hẳn code máy để lấy y hệt GitHub (CẨN THẬN):")
            print(f"      1. Chạy: {abort_cmd}  tiếp theo  git reset --hard {merge_target}")
            print("      2. (--hard sẽ XÓA SẠCH sửa đổi chưa commit; git reset thường chỉ rút khỏi hàng chờ.)")
            if stashed:
                print("  • Lấy lại code đã cất tạm (stash):")
                print("      git stash list  (xem ngăn tạm)  |  git stash pop  (lấy lại)")
        git_dir = repo_dir / ".git"
        in_progress = any((git_dir / marker).exists() for marker in ("MERGE_HEAD", "rebase-merge", "rebase-apply"))
        if stashed:
            if not has_conflicts and not in_progress:
                pop_res = _run_git(git_bin, ["stash", "pop"], repo_dir, timeout=30)
                if pop_res.returncode == 0:
                    print("✔ Đã tự động khôi phục các thay đổi cục bộ từ stash.")
                else:
                    print("Lưu ý: thay đổi cục bộ của bạn vẫn an toàn trong 'git stash list'.")
            else:
                print("Lưu ý: thay đổi cục bộ của bạn vẫn an toàn trong 'git stash list'.")
        return False

    if stashed:
        pop_res = _run_git(git_bin, ["stash", "pop"], repo_dir, timeout=30)
        if pop_res.returncode == 0:
            print("✔ Đã khôi phục các thay đổi cục bộ từ stash.")
        else:
            print(
                f"⚠ Đã đồng bộ code remote nhưng git stash pop bị xung đột:\n"
                f"{pop_res.stderr.strip() or pop_res.stdout.strip()}\n"
                f"Kiểm tra 'git status' để xử lý (stash vẫn được giữ lại)."
            )

    _refresh_ahead_behind(git_bin, repo_dir, status)
    new_head = status["head_sha"]
    if new_head and new_head != old_head:
        last_log = _run_git(git_bin, ["log", "-1", "--format=%h · %an · %s"], repo_dir, timeout=5)
        print(f"✔ Đồng bộ thành công! Commit hiện tại: {last_log.stdout.strip()}")
        diff_res = _run_git(git_bin, ["diff", "--stat", f"{old_head}..{new_head}"], repo_dir, timeout=15)
        if diff_res.returncode == 0 and diff_res.stdout.strip():
            print(diff_res.stdout.strip())
        py_chk = _run_git(git_bin, ["diff", "--name-only", f"{old_head}..{new_head}"], repo_dir, timeout=10)
        if any(line.strip().endswith(".py") for line in py_chk.stdout.splitlines()):
            print("ℹ Có file Python (.py) vừa được cập nhật — có thể khởi động lại CLI ('reload') để chạy bản mới nhất.")
    else:
        print("✔ Mã nguồn đã được đồng bộ với remote.")
    return True


def check_remote_updates(
    repo_dir: Path = ROOT,
    interactive: bool = True,
    show_uptodate: bool = True,
    timeout: int = 10,
    allow_manual_fetch_fallback: bool = False,
) -> dict:
    """Inspect remote for newer commits on startup/demand and let the user fetch, merge, or pull."""
    try:
        from rich.console import Console
        with Console().status("[dim]Đang kiểm tra code mới trên remote...[/]", spinner="dots"):
            status = inspect_remote_status(repo_dir=repo_dir, timeout=timeout)
    except ImportError:
        status = inspect_remote_status(repo_dir=repo_dir, timeout=timeout)
    if not status["is_git_repo"] or status["detached"] or not status["remote_url"]:
        return status

    remote_label = status["upstream"] or f"{status['remote_name']}/{status['branch']}"
    if not status["remote_reachable"] and not status["has_update"]:
        if show_uptodate:
            reason = f" ({status['error']})" if status["error"] else ""
            print(f"⚠ Không kiểm tra được remote {remote_label}{reason} — gõ 'remote' để thử lại.")
        if allow_manual_fetch_fallback and interactive:
            raw_fb = input(f"Thử chạy trực tiếp 'git fetch {status['remote_name']}'? (y/N): ").strip().lower()
            if raw_fb in ("y", "yes"):
                _execute_remote_sync_action(status["git_bin"], repo_dir, status, "fetch")
                if not status["has_update"]:
                    return status
            else:
                return status
        else:
            return status

    if not status["has_update"]:
        if show_uptodate:
            if status["ahead"] > 0:
                print(f"ℹ Remote ({remote_label}) không có commit mới (máy đang có {status['ahead']} commit chưa push).")
            else:
                print(f"✔ Remote ({remote_label}) không có code mới — đang ở phiên bản mới nhất.")
            if status["new_remote_branches"]:
                print(f"ℹ Phát hiện nhánh mới trên remote: {', '.join(status['new_remote_branches'][:8])} (gõ 'remote' hoặc 'sync' để xem).")
                if allow_manual_fetch_fallback and interactive:
                    raw_nb = input(f"Chạy 'git fetch --prune {status['remote_name']}' để lấy nhánh mới về xem? (y/N): ").strip().lower()
                    if raw_nb in ("y", "yes"):
                        _execute_remote_sync_action(status["git_bin"], repo_dir, status, "fetch")
            if status["dirty_count"] > 0:
                print(f"📤 Trên máy đang có {status['dirty_count']} file thay đổi chưa push (gõ '11' / 'sync' để kiểm tra remote & đẩy lên):")
                for f_line in status["dirty_files"][:10]:
                    print(f"    • {f_line}")
                if status["dirty_count"] > 10:
                    print(f"    ... và {status['dirty_count'] - 10} file khác")
        return status

    if not interactive:
        _render_remote_update_panel(status)
        return status

    try:
        from rich.prompt import Prompt
        has_rich = True
    except ImportError:
        has_rich = False

    git_bin = status["git_bin"]
    while status["has_update"]:
        _render_remote_update_panel(status)
        _print_git_sync_legend("remote_update")
        print("Tùy chọn đồng bộ với remote:")
        print("  1. Fetch (git fetch — tải thông tin commit mới về xem trước, chưa đổi code)")
        print("  2. Merge (git fetch + git merge — gộp thay đổi remote vào nhánh hiện tại)")
        print("  3. Pull  (git pull --no-rebase — tải và gộp trực tiếp về máy)")
        print("  4. Pull --rebase (git pull --rebase — đặt commit local lên trên commit remote)")
        print("  0. Bỏ qua (giữ nguyên code hiện tại)")

        if has_rich:
            choice = Prompt.ask("Chọn thao tác đồng bộ", choices=["0", "1", "2", "3", "4"], default="0").strip()
        else:
            raw = input("Chọn thao tác đồng bộ (1=fetch, 2=merge, 3=pull, 4=rebase, 0=bỏ qua) [0]: ").strip()
            choice = raw if raw in ("0", "1", "2", "3", "4") else "0"

        if choice == "0":
            print("Đã bỏ qua cập nhật remote.")
            break
        if choice == "1":
            _execute_remote_sync_action(git_bin, repo_dir, status, "fetch")
            if not status["has_update"]:
                print("✔ Đã fetch xong — nhánh hiện tại đã khớp với remote.")
                break
            continue
        action_map = {"2": "merge", "3": "pull", "4": "rebase"}
        if _execute_remote_sync_action(git_bin, repo_dir, status, action_map[choice]):
            break
    return status


def _poll_remote_snapshot(repo_dir: Path = ROOT, timeout: int = 6) -> dict:
    """Fast background-safe poll of remote branch heads without scanning working-tree dirty files."""
    git_bin = _find_git_bin()
    snap = {
        "valid": False,
        "branch": "",
        "remote_name": "origin",
        "remote_url": "",
        "remote_label": "",
        "head_sha": "",
        "tracking_sha": "",
        "remote_sha": "",
        "remote_branches": {},
        "new_remote_branches": [],
        "remote_reachable": False,
        "has_unfetched": False,
    }
    if not git_bin or not (repo_dir / ".git").is_dir():
        return snap

    def _out(args: list[str]) -> str:
        try:
            r = _run_git(git_bin, args, repo_dir, timeout=5)
            return r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    branch = _out(["symbolic-ref", "--short", "HEAD"])
    if not branch:
        return snap
    upstream = _out(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    remote_name = upstream.split("/", 1)[0] if upstream and "/" in upstream else "origin"
    target_branch = upstream.split("/", 1)[1] if upstream and "/" in upstream else branch
    remote_url = _out(["remote", "get-url", remote_name])
    if not remote_url:
        return snap

    snap["valid"] = True
    snap["branch"] = branch
    snap["remote_name"] = remote_name
    snap["remote_url"] = remote_url
    snap["remote_label"] = upstream or f"{remote_name}/{target_branch}"
    snap["head_sha"] = _out(["rev-parse", "HEAD"])
    snap["tracking_sha"] = _out(["rev-parse", "@{u}"]) if upstream else _out(["rev-parse", f"refs/remotes/{remote_name}/{target_branch}"])

    remote_branches: dict[str, str] = {}
    try:
        ls_res = _run_git(git_bin, ["ls-remote", "--heads", remote_name], repo_dir, timeout=timeout, non_interactive=True)
        if ls_res.returncode == 0:
            snap["remote_reachable"] = True
            for line in ls_res.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1].startswith("refs/heads/"):
                    remote_branches[parts[1][len("refs/heads/"):]] = parts[0]
    except (OSError, subprocess.TimeoutExpired):
        pass

    if not snap["remote_reachable"]:
        ipv4_heads = _github_ipv4_heads(remote_url, timeout=min(timeout, 6))
        if ipv4_heads:
            snap["remote_reachable"] = True
            remote_branches = ipv4_heads

    if snap["remote_reachable"]:
        snap["remote_branches"] = remote_branches
        snap["remote_sha"] = remote_branches.get(target_branch, "")
        local_heads = set(_out(["for-each-ref", "--format=%(refname:short)", "refs/heads"]).splitlines())
        rem_prefix = f"{remote_name}/"
        remote_tracked = {
            ref[len(rem_prefix):]
            for ref in _out(["for-each-ref", "--format=%(refname:short)", f"refs/remotes/{remote_name}"]).splitlines()
            if ref.startswith(rem_prefix) and not ref.endswith("/HEAD")
        }
        known_branches = local_heads | remote_tracked
        snap["new_remote_branches"] = sorted(b for b in remote_branches if b not in known_branches)
        rsha = snap["remote_sha"]
        snap["has_unfetched"] = bool(rsha and rsha != snap["head_sha"] and rsha != snap["tracking_sha"])
    return snap


def snapshot_cli_code_files(repo_dir: Path = ROOT) -> dict[str, tuple[int, int]]:
    """Capture (mtime_ns, size) of local CLI/source/reproduction Python files to detect on-disk code changes."""
    root = Path(repo_dir)
    tracked: list[Path] = []
    for name in ("cli.py", "run_pipeline.py", "build_bundle.py"):
        p = root / name
        if p.is_file():
            tracked.append(p)
    for sub in ("src", "reproduction", "queries"):
        sub_dir = root / sub
        if sub_dir.is_dir():
            for p in sorted(sub_dir.rglob("*.py")):
                if "__pycache__" not in p.parts and p.is_file():
                    tracked.append(p)
    snap: dict[str, tuple[int, int]] = {}
    for p in tracked:
        try:
            st = p.stat()
            snap[p.relative_to(root).as_posix()] = (int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size))
        except OSError:
            continue
    return snap


def snapshot_workspace_data_files(repo_dir: Path = ROOT) -> dict[str, tuple[int, int]]:
    """Capture (mtime_ns, size) of tracked dataset JSONs, prompts, configs, and notebooks."""
    root = Path(repo_dir)
    tracked: list[Path] = []
    for rel in (
        ".gitignore",
        "README.md",
        "requirements.txt",
        "config.example.json",
        "notebooks/llmxcpg_full_pipeline.ipynb",
        "notebooks/kernel-metadata.example.json",
    ):
        p = root / rel
        if p.is_file():
            tracked.append(p)
    for sub in ("data/data_original", "data/data_slice"):
        sub_dir = root / sub
        if sub_dir.is_dir():
            tracked.extend(p for p in sorted(sub_dir.glob("*.json")) if p.is_file())
    for sub in ("prompts", "configs", "notebooks"):
        sub_dir = root / sub
        if sub_dir.is_dir():
            for p in sorted(sub_dir.rglob("*")):
                if p.is_file() and ".kaggle_build" not in p.parts and "__pycache__" not in p.parts:
                    if not (sub == "notebooks" and p.name == "kernel-metadata.json"):
                        tracked.append(p)
    snap: dict[str, tuple[int, int]] = {}
    for p in tracked:
        try:
            st = p.stat()
            snap[p.relative_to(root).as_posix()] = (int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size))
        except OSError:
            continue
    return snap


def snapshot_git_pushable_changes(repo_dir: Path = ROOT) -> dict[str, tuple[str, int, int]]:
    """Capture all non-ignored GitHub-pushable working tree changes via `git status --porcelain -uall`."""
    root = Path(repo_dir)
    git_bin = _find_git_bin()
    if not git_bin or not (root / ".git").is_dir():
        return {}
    try:
        res = subprocess.run(
            [git_bin, "-C", str(root), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if res.returncode != 0:
            return {}
    except Exception:
        return {}

    snap: dict[str, tuple[str, int, int]] = {}
    for raw_line in res.stdout.splitlines():
        if len(raw_line) < 4:
            continue
        code = raw_line[:2]
        rel = raw_line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        rel = rel.strip('"').replace("\\", "/")
        if not rel:
            continue
        full_p = root / rel
        if full_p.is_file():
            try:
                st = full_p.stat()
                snap[rel] = (code, int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size))
            except OSError:
                snap[rel] = (code, 0, 0)
        else:
            snap[rel] = (code, -1, -1)
    return snap


def capture_cli_launch_command() -> tuple[str, list[str]]:
    """Capture original working directory and argv command needed to relaunch this CLI."""
    cwd = os.getcwd()
    main_mod = sys.modules.get("__main__")
    spec = getattr(main_mod, "__spec__", None)
    if spec is not None and getattr(spec, "name", None):
        return cwd, ["-m", spec.name, *sys.argv[1:]]
    entry = sys.argv[0] if sys.argv else "cli.py"
    if entry and not os.path.isabs(entry):
        entry = os.path.abspath(entry)
    return cwd, [entry, *sys.argv[1:]]


def restart_cli_process(initial_cwd: str, launch_args: list[str]) -> int:
    """Relaunch the current Python CLI in-place (POSIX execv) or cleanly chained (Windows)."""
    cmd = [sys.executable, *launch_args]
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name != "nt":
        os.chdir(initial_cwd)
        os.execv(sys.executable, cmd)
    res = subprocess.run(cmd, cwd=initial_cwd, check=False)
    return int(res.returncode)


def _render_code_reload_notice(changed_files: list[str], is_live_idle: bool = False) -> None:
    """Print notice when on-disk Python source files differ from the running CLI process."""
    lines = [f"🔄 Phát hiện {len(changed_files)} file Python trên máy vừa thay đổi (CLI đang chạy code cũ):"]
    for f in changed_files[:8]:
        lines.append(f"    • {f}")
    if len(changed_files) > 8:
        lines.append(f"    ... và {len(changed_files) - 8} file khác")
    if is_live_idle:
        lines.append("Gõ 'reload' hoặc nhấn [Enter] để chọn thoát & chạy lại python cli.py.")

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel(
            "\n".join(lines),
            title="[bold cyan]Code Python Trên Máy Đã Thay Đổi[/]",
            border_style="bright_cyan",
            box=box.ROUNDED,
        ))
    except ImportError:
        print("\n=== CODE PYTHON TRÊN MÁY ĐÃ THAY ĐỔI ===")
        for ln in lines:
            print(f"  {ln}")
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except OSError:
        pass


def _render_data_change_notice(changed_files: list[str]) -> None:
    """Print notice when dataset JSONs, bundle ZIP, prompts, or notebook change on disk."""
    lines = [f"📦 Phát hiện {len(changed_files)} file dữ liệu / bundle trên máy vừa thay đổi:"]
    for f in changed_files[:8]:
        lines.append(f"    • {f}")
    if len(changed_files) > 8:
        lines.append(f"    ... và {len(changed_files) - 8} file khác")
    lines.append("Gõ 'menu' hoặc 'status' để xem số liệu & trạng thái bundle mới nhất.")

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel(
            "\n".join(lines),
            title="[bold green]Dữ Liệu / Bundle Trên Máy Đã Cập Nhật[/]",
            border_style="green",
            box=box.ROUNDED,
        ))
    except ImportError:
        print("\n=== DỮ LIỆU / BUNDLE TRÊN MÁY ĐÃ CẬP NHẬT ===")
        for ln in lines:
            print(f"  {ln}")
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except OSError:
        pass


def _render_git_dirty_notice(changed_entries: list[str]) -> None:
    """Print notice when new or modified GitHub-pushable files are detected on disk."""
    lines = [f"📤 Phát hiện {len(changed_entries)} file thay đổi sẵn sàng đẩy lên GitHub (chưa push):"]
    for entry in changed_entries[:8]:
        lines.append(f"    • {entry}")
    if len(changed_entries) > 8:
        lines.append(f"    ... và {len(changed_entries) - 8} file khác")
    lines.append("Gõ '11' (sync) để kiểm tra remote & đẩy lên GitHub (gõ 'watch off' nếu muốn tắt).")

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel(
            "\n".join(lines),
            title="[bold yellow]Phát Hiện File Thay Đổi Sẵn Sàng Push GitHub[/]",
            border_style="yellow",
            box=box.ROUNDED,
        ))
    except ImportError:
        print("\n=== PHÁT HIỆN FILE THAY ĐỔI SẴN SÀNG PUSH GITHUB ===")
        for ln in lines:
            print(f"  {ln}")
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except OSError:
        pass


def _render_realtime_remote_notice(event: dict) -> None:
    """Render a compact notification box when a new remote push is detected."""
    title_text = f"🔔 Remote Có Cập Nhật Mới ({event['time']})"
    lines = [
        f"Nhánh       : {event['branch']} -> {event['remote_label']}",
    ]
    if event.get("has_unfetched") and event.get("remote_sha"):
        sha_line = f"{event.get('head_sha', '')[:7] or '-'} -> {event['remote_sha'][:7]}"
        if event.get("author") or event.get("message"):
            meta_parts = [p for p in (event.get("author", ""), event.get("message", "")) if p]
            sha_line += f" ({' · '.join(meta_parts)})"
        lines.append(f"Commit mới  : {sha_line}")
    if event.get("new_branches"):
        lines.append(f"Nhánh mới   : {', '.join(event['new_branches'][:6])}")
    lines.append("Gõ 'remote' để xem chi tiết & Fetch / Merge / Pull.")

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel(
            "\n".join(lines),
            title=f"[bold yellow]{title_text}[/]",
            border_style="bright_yellow",
            box=box.ROUNDED,
        ))
    except ImportError:
        print(f"\n=== {title_text} ===")
        for ln in lines:
            print(f"  {ln}")
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except OSError:
        pass


class RemoteUpdateWatcher:
    """Background daemon watcher for remote Git pushes and local Python code changes."""

    def __init__(
        self,
        repo_dir: Path = ROOT,
        interval: float = 20.0,
        code_interval: float = 2.5,
        initial_status: dict | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir)
        self.interval = max(5.0, float(interval))
        self.code_interval = max(1.0, float(code_interval))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._idle = False
        self._live_print_ready = False
        self._paused = False
        self._last_sig: tuple | None = None
        self._pending_events: list[dict] = []
        self._code_baseline = snapshot_cli_code_files(self.repo_dir)
        self._last_code_sig = dict(self._code_baseline)
        self._pending_code_files: list[str] = []
        self._code_reload_prompt_pending = False
        self._last_data_sig = snapshot_workspace_data_files(self.repo_dir)
        self._pending_data_files: list[str] = []
        self._last_git_dirty_sig = snapshot_git_pushable_changes(self.repo_dir)
        self._pending_git_dirty_files: list[str] = []
        if initial_status:
            self.set_baseline(initial_status)

    @staticmethod
    def _sig_from_status(status: dict) -> tuple:
        return (
            status.get("branch", ""),
            status.get("remote_sha", ""),
            tuple(sorted(status.get("new_remote_branches") or [])),
        )

    def set_baseline(self, status: dict) -> None:
        """Record current remote state as seen and drop obsolete queued notices."""
        if not status:
            return
        with self._lock:
            self._last_sig = self._sig_from_status(status)
            rsha = status.get("remote_sha", "")
            head = status.get("head_sha", "")
            tracking = status.get("tracking_sha", "")
            if not status.get("has_unfetched") and not status.get("new_remote_branches"):
                self._pending_events.clear()
            elif rsha and (rsha == head or rsha == tracking):
                self._pending_events = [e for e in self._pending_events if e.get("new_branches")]

    def refresh_baseline(self) -> None:
        """Re-snapshot local/remote baseline immediately (call after manual remote/sync commands)."""
        snap = _poll_remote_snapshot(self.repo_dir, timeout=6)
        if snap.get("valid"):
            self.set_baseline(snap)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._paused

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
        self._wake_event.set()

    def set_interval(self, seconds: float) -> None:
        self.interval = max(5.0, float(seconds))
        self._wake_event.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="remote-git-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def refresh_data_baseline(self) -> None:
        """Re-snapshot local dataset/bundle/notebook files and Git working tree after CLI updates them."""
        cur = snapshot_workspace_data_files(self.repo_dir)
        cur_git = snapshot_git_pushable_changes(self.repo_dir)
        with self._lock:
            self._last_data_sig = cur
            self._pending_data_files.clear()
            self._last_git_dirty_sig = cur_git
            self._pending_git_dirty_files.clear()

    def refresh_git_dirty_baseline(self) -> None:
        """Re-snapshot GitHub-pushable working tree changes after commit/push/sync."""
        cur_git = snapshot_git_pushable_changes(self.repo_dir)
        with self._lock:
            self._last_git_dirty_sig = cur_git
            self._pending_git_dirty_files.clear()

    def check_data_changes(self) -> list[str]:
        """Detect modified/added/removed dataset JSONs, bundle ZIP, prompts, or notebook."""
        cur = snapshot_workspace_data_files(self.repo_dir)
        with self._lock:
            prev = self._last_data_sig
            changed = sorted({k for k in set(cur) | set(prev) if cur.get(k) != prev.get(k)})
            if not changed:
                return []
            self._last_data_sig = cur
            can_live_print = self._idle and self._live_print_ready
            if can_live_print:
                self._pending_data_files.clear()
            else:
                for f in changed:
                    if f not in self._pending_data_files:
                        self._pending_data_files.append(f)
        if can_live_print:
            _render_data_change_notice(changed)
        return changed

    def check_git_dirty_changes(self, suppress_paths: set[str] | None = None, repo_dir: Path | None = None) -> list[str]:
        """Detect newly modified/added/deleted non-ignored Git files ready to push."""
        cur = snapshot_git_pushable_changes(Path(repo_dir) if repo_dir is not None else self.repo_dir)
        suppress = suppress_paths or set()
        with self._lock:
            prev = self._last_git_dirty_sig
            newly_changed = []
            for path in sorted(cur):
                if cur.get(path) != prev.get(path) and path not in suppress:
                    code = str(cur[path][0]).strip() or "M"
                    tag = "+" if code == "??" else code
                    newly_changed.append(f"[{tag}] {path}")
            self._last_git_dirty_sig = cur
            if not newly_changed:
                return []
            can_live_print = self._idle and self._live_print_ready
            if can_live_print:
                self._pending_git_dirty_files.clear()
            else:
                for entry in newly_changed:
                    if entry not in self._pending_git_dirty_files:
                        self._pending_git_dirty_files.append(entry)
        if can_live_print:
            _render_git_dirty_notice(newly_changed)
        return newly_changed

    def check_now(self) -> dict | None:
        """Poll immediately and queue/return event if remote changed."""
        code_ch = set(self.check_code_changes())
        data_ch = set(self.check_data_changes())
        self.check_git_dirty_changes(suppress_paths=code_ch | data_ch)
        return self._poll_once()

    def check_code_changes(self) -> list[str]:
        """Detect modified/added/removed local Python files compared to last seen snapshot."""
        cur = snapshot_cli_code_files(self.repo_dir)
        with self._lock:
            prev = self._last_code_sig
            changed = sorted(
                {k for k in set(cur) | set(prev) if cur.get(k) != prev.get(k)}
            )
            if not changed:
                return []
            self._last_code_sig = cur
            for f in changed:
                if f not in self._pending_code_files:
                    self._pending_code_files.append(f)
            self._code_reload_prompt_pending = True
            can_live_print = self._idle and self._live_print_ready
            snapshot_pending = list(self._pending_code_files)
        if can_live_print:
            _render_code_reload_notice(snapshot_pending, is_live_idle=True)
        return changed

    @property
    def has_pending_code_reload(self) -> bool:
        with self._lock:
            return self._code_reload_prompt_pending and bool(self._pending_code_files)

    def dismiss_code_reload(self) -> None:
        with self._lock:
            self._code_reload_prompt_pending = False
            self._pending_code_files.clear()

    def offer_code_reload(self, default_restart: bool = False, interactive: bool = True) -> bool:
        """If local .py files changed, show changed files and let user choose 1 (restart) or 0 (keep)."""
        with self._lock:
            if not self._code_reload_prompt_pending or not self._pending_code_files:
                return False
            changed = list(self._pending_code_files)
            self._code_reload_prompt_pending = False
            self._pending_code_files.clear()

        _render_code_reload_notice(changed, is_live_idle=False)
        if not (interactive and sys.stdin.isatty()):
            return False

        print("  1 : Thoát phiên hiện tại & chạy lại CLI bản mới nhất")
        print("  0 : Tiếp tục dùng phiên hiện tại")
        default_key = "1" if default_restart else "0"
        try:
            try:
                from rich.prompt import Prompt
                choice = Prompt.ask("Chọn thao tác", choices=["0", "1"], default=default_key).strip()
            except ImportError:
                raw = input(f"Chọn thao tác [0/1] ({default_key}): ").strip()
                choice = raw if raw in ("0", "1") else default_key
        except (EOFError, KeyboardInterrupt):
            choice = "0"
        if choice == "1":
            print("🔄 Đang thoát phiên cũ và khởi động lại CLI...")
            return True
        print("ℹ Đã giữ phiên hiện tại — gõ 'reload' bất cứ lúc nào để khởi động lại sau.")
        return False

    def flush_pending(self) -> int:
        """Print any notifications collected while CLI was busy or fallback-blocking."""
        with self._lock:
            events = [self._pending_events[-1]] if self._pending_events else []
            self._pending_events.clear()
            data_files = list(self._pending_data_files)
            self._pending_data_files.clear()
            git_dirty = list(self._pending_git_dirty_files)
            self._pending_git_dirty_files.clear()
        for ev in events:
            _render_realtime_remote_notice(ev)
        if data_files:
            _render_data_change_notice(data_files)
        if git_dirty:
            _render_git_dirty_notice(git_dirty)
        return len(events) + (1 if data_files else 0) + (1 if git_dirty else 0)

    @contextlib.contextmanager
    def idle_prompt(self, live_print_ready: bool = False):
        """Mark CLI as idle waiting for user command; enable immediate notices only under patch_stdout."""
        with self._lock:
            self._idle = True
            self._live_print_ready = live_print_ready
            flushed_now = [self._pending_events[-1]] if self._pending_events else []
            self._pending_events.clear()
            data_now = list(self._pending_data_files)
            self._pending_data_files.clear()
            git_dirty_now = list(self._pending_git_dirty_files)
            self._pending_git_dirty_files.clear()
        for ev in flushed_now:
            _render_realtime_remote_notice(ev)
        if data_now:
            _render_data_change_notice(data_now)
        if git_dirty_now:
            _render_git_dirty_notice(git_dirty_now)
        try:
            yield
        finally:
            with self._lock:
                self._idle = False
                self._live_print_ready = False

    def _poll_once(self) -> dict | None:
        snap = _poll_remote_snapshot(self.repo_dir, timeout=6)
        if not snap.get("valid") or not snap.get("remote_reachable"):
            return None

        sig = self._sig_from_status(snap)
        with self._lock:
            prev_sig = self._last_sig
            if sig == prev_sig:
                return None
            # Only update _last_sig now; notify only if there is actually something new to pull/inspect.
            self._last_sig = sig
            prev_branches = set(prev_sig[2]) if prev_sig and len(prev_sig) >= 3 else set()

        new_branches = [b for b in snap["new_remote_branches"] if b not in prev_branches]
        has_unfetched = bool(snap["has_unfetched"])
        if not has_unfetched and not new_branches:
            return None

        author, message = ("", "")
        if has_unfetched and snap["remote_sha"]:
            author, message = _github_api_commit_summary(snap["remote_url"], snap["remote_sha"], timeout=4)

        event = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "branch": snap["branch"],
            "remote_label": snap["remote_label"],
            "head_sha": snap["head_sha"],
            "remote_sha": snap["remote_sha"],
            "has_unfetched": has_unfetched,
            "new_branches": new_branches,
            "author": author,
            "message": message,
        }
        with self._lock:
            can_live_print = self._idle and self._live_print_ready
            if not can_live_print:
                self._pending_events.append(event)
        if can_live_print:
            _render_realtime_remote_notice(event)
        return event

    def _run_loop(self) -> None:
        last_remote_poll = time.monotonic()
        while not self._stop_event.is_set():
            wait_secs = min(self.code_interval, self.interval)
            self._wake_event.wait(timeout=wait_secs)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            with self._lock:
                paused = self._paused
            if paused:
                continue
            try:
                code_ch = set(self.check_code_changes())
                data_ch = set(self.check_data_changes())
                self.check_git_dirty_changes(suppress_paths=code_ch | data_ch)
            except Exception:
                pass
            now = time.monotonic()
            if now - last_remote_poll >= self.interval:
                last_remote_poll = now
                try:
                    self._poll_once()
                except Exception:
                    pass


def create_prompt_session():
    """Return a prompt_toolkit PromptSession when running in an interactive TTY, else None."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    try:
        from prompt_toolkit import PromptSession
        return PromptSession()
    except ImportError:
        return None


def prompt_with_remote_watcher(
    watcher: RemoteUpdateWatcher | None,
    session,
    pt_html_prompt: str,
    rich_prompt: str,
    plain_prompt: str,
    has_rich: bool = True,
) -> str:
    """Read a REPL command while delivering realtime watcher notices cleanly in idle/busy modes."""
    if watcher is not None:
        watcher.flush_pending()

    if session is not None:
        try:
            from prompt_toolkit.formatted_text import HTML
            from prompt_toolkit.patch_stdout import patch_stdout

            print()
            with patch_stdout(raw=True):
                ctx = watcher.idle_prompt(live_print_ready=True) if watcher is not None else contextlib.nullcontext()
                with ctx:
                    return session.prompt(HTML(pt_html_prompt)).strip()
        except ImportError:
            pass

    ctx = watcher.idle_prompt(live_print_ready=False) if watcher is not None else contextlib.nullcontext()
    with ctx:
        if has_rich:
            from rich.prompt import Prompt
            val = Prompt.ask(rich_prompt).strip()
        else:
            val = input(f"{plain_prompt} ").strip()
    if watcher is not None:
        watcher.flush_pending()
    return val


def handle_watch_command(watcher: RemoteUpdateWatcher | None, arg: str, has_prompt_toolkit: bool) -> None:
    """Handle 'watch [on|off|now|<seconds>]' interactive command cleanly."""
    if watcher is None:
        print("Remote watcher chưa được khởi tạo.")
        return
    sub = (arg or "").strip().lower()
    if not sub or sub == "status":
        mode = "tức thì (prompt_toolkit)" if has_prompt_toolkit else "khi nhấn Enter / xong lệnh (chưa cài prompt_toolkit)"
        state = "ĐANG BẬT" if watcher.is_running else "TẠM DỪNG"
        print(f"🔔 Remote Watcher: {state} | Chu kỳ: {int(watcher.interval)}s | Hiển thị: {mode}")
        print("   Lệnh nhanh: 'watch now' (kiểm tra ngay), 'watch on/off', 'watch <giây>' (vd: watch 15)")
        return
    if sub in ("off", "pause", "stop"):
        watcher.set_paused(True)
        print("⏸ Đã tạm dừng kiểm tra remote ngầm (gõ 'watch on' để bật lại).")
    elif sub in ("on", "resume", "start"):
        watcher.set_paused(False)
        print(f"▶ Đã bật lại kiểm tra remote ngầm (mỗi {int(watcher.interval)}s).")
    elif sub in ("now", "check", "refresh"):
        print("Đang kiểm tra remote ngay...")
        ev = watcher.check_now()
        if ev:
            watcher.flush_pending()
        else:
            print("✔ Chưa phát hiện commit mới nào trên remote.")
    elif sub.isdigit():
        secs = max(5, int(sub))
        watcher.set_interval(secs)
        watcher.set_paused(False)
        print(f"✔ Đã đặt chu kỳ kiểm tra remote ngầm: mỗi {secs} giây.")
    else:
        print("Cú pháp: watch [status | now | on | off | <giây>]")
