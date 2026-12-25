"""Shell lifecycle tests for TF-26 (hook push, self-update lock, installer).

Run with:
    .venv/bin/python -m unittest client.test_hook_lifecycle -v

Exercises client/tokenfold-usage-push.sh, client/tokenfold-update.sh, and
client/install-tokenfold-hook.sh against local temp $HOME directories and
file:// fixtures with zero network access and zero wall-clock sleeps.
"""

import json
import os
import pathlib
import shutil
import subprocess
import tarfile
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
INSTALLER_SRC = HERE / "install-tokenfold-hook.sh"
UPDATER_SRC = HERE / "tokenfold-update.sh"
PUSH_WRAPPER_SRC = HERE / "tokenfold-usage-push.sh"

BASH = shutil.which("bash") or "/bin/bash"
SH = shutil.which("sh") or "/bin/sh"
PYTHON = shutil.which("python3") or "/usr/bin/python3"


class _ShellFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="tokenfold-tf26-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.hooks_dir = self.home / ".claude" / "usage-telemetry"
        self.config_dir = self.home / ".config"

    def _base_env(self, extra=None):
        env = dict(os.environ)
        env["HOME"] = str(self.home)
        for key in (
            "TOKENFOLD_URL",
            "TOKENFOLD_API_KEY",
            "TOKENFOLD_MIN_INTERVAL",
            "TOKENFOLD_NO_UPDATE",
            "TOKENFOLD_PUSH",
            "TOKENFOLD_UPDATE_API",
            "TOKENFOLD_UPDATE_TARBALL_BASE",
        ):
            env.pop(key, None)
        if extra:
            env.update(extra)
        return env

    def _make_update_fixture(self, sha: str, installer_body: str):
        api_file = self.tmp / f"api-{sha[:8]}.json"
        api_file.write_text(json.dumps([{"sha": sha}]))

        tree = self.tmp / f"tree-{sha[:8]}" / "tokenfold-main" / "client"
        tree.mkdir(parents=True)
        stub = tree / "install-tokenfold-hook.sh"
        stub.write_text(installer_body)
        stub.chmod(0o755)

        tar_dir = self.tmp / f"tarballs-{sha[:8]}"
        tar_dir.mkdir()
        tar_path = tar_dir / sha
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(tree.parent, arcname="tokenfold-main")
        return api_file.as_uri(), tar_dir.as_uri()


class InstallerLifecycleTest(_ShellFixture):
    def test_cleanup_only_succeeds_without_server_url_or_token(self):
        """TF-26 Conflict 1: --cleanup-only must not require --url or config URL."""
        stray = self.home / "claude-stats-push.py"
        stray.write_text("# legacy pusher\n")
        la_dir = self.home / "Library" / "LaunchAgents"
        la_dir.mkdir(parents=True)
        legacy_plist = la_dir / "com.tokenfold.push.plist"
        legacy_plist.write_text("<plist/>\n")

        proc = subprocess.run(
            [BASH, str(INSTALLER_SRC), "--cleanup-only"],
            capture_output=True,
            text=True,
            env=self._base_env(),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertFalse(stray.exists(), "legacy script must be retired")
        self.assertFalse(legacy_plist.exists(), "legacy plist must be retired")
        backups = list(self.home.glob("claude-stats-push.py.bak-tokenfold-*"))
        self.assertEqual(len(backups), 1)

    def test_failed_automatic_watch_reload_does_not_fail_the_update(self):
        """With no GUI session launchctl fails. A self-update must still finish,
        or each push downloads and installs again. --watch still fails."""
        proc, _ = self._run_with_mock_launchctl("exit 1")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("could not reload the resident watcher", proc.stdout)
        proc, _ = self._run_with_mock_launchctl("exit 1", "--watch")
        self.assertNotEqual(proc.returncode, 0)

    def test_installer_replaces_scripts_and_never_writes_into_them(self):
        """The updater runs while the installer replaces it: sh reads a script
        as it goes, so the running file must keep its content."""
        self.hooks_dir.mkdir(parents=True)
        names = ("tokenfold-update.sh", "tokenfold-usage-push.sh", "tokenfold-push.py")
        for name in names:
            (self.hooks_dir / name).write_text("# old\n")
        running = [open(self.hooks_dir / name) for name in names]
        proc, _ = self._run_with_mock_launchctl("exit 0")
        old = [f.read() for f in running]
        for f in running:
            f.close()
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(old, ["# old\n"] * 3)
        self.assertEqual((self.hooks_dir / names[0]).read_text(), UPDATER_SRC.read_text())
        self.assertTrue(os.access(self.hooks_dir / names[0], os.X_OK))
        self.assertTrue(os.access(self.hooks_dir / names[1], os.X_OK))
        self.assertEqual(sorted(p.name for p in self.hooks_dir.iterdir()),
                         sorted([*names, "hook.sh"]))

    def test_installer_reloads_existing_watch_agent_without_watch_flag(self):
        """TF-26 Conflict 2b: updating scripts reloads an existing watch LaunchAgent."""
        proc, launchctl_log = self._run_with_mock_launchctl("exit 0")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(launchctl_log.exists(), "launchctl must reload existing watch agent")
        calls = launchctl_log.read_text().splitlines()
        self.assertTrue(
            any("bootout" in ln and "com.jaedynchilton.tokenfold-watch" in ln for ln in calls),
            calls,
        )
        self.assertTrue(
            any("bootstrap" in ln and "com.jaedynchilton.tokenfold-watch.plist" in ln for ln in calls),
            calls,
        )

    def _run_with_mock_launchctl(self, result, *args):
        la_dir = self.home / "Library" / "LaunchAgents"
        la_dir.mkdir(parents=True, exist_ok=True)
        existing_plist = la_dir / "com.jaedynchilton.tokenfold-watch.plist"
        existing_plist.write_text("<plist>old</plist>\n")

        bin_dir = self.tmp / "mock-bin"
        bin_dir.mkdir(exist_ok=True)
        launchctl_log = self.tmp / "launchctl.log"

        mock_uname = bin_dir / "uname"
        mock_uname.write_text("#!/bin/sh\necho Darwin\n")
        mock_uname.chmod(0o755)

        mock_launchctl = bin_dir / "launchctl"
        mock_launchctl.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {json.dumps(str(launchctl_log))}\n{result}\n"
        )
        mock_launchctl.chmod(0o755)

        mock_curl = bin_dir / "curl"
        mock_curl.write_text("#!/bin/sh\nprintf '200'\nexit 0\n")
        mock_curl.chmod(0o755)

        env = self._base_env({"PATH": f"{bin_dir}:{os.environ['PATH']}"})
        proc = subprocess.run(
            [
                BASH,
                str(INSTALLER_SRC),
                "--url",
                "https://tokenfold.example.test",
                "--token",
                "test-secret-token",
                "--no-push",
                "--keep-legacy",
                *args,
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        return proc, launchctl_log


class SelfUpdaterLifecycleTest(_ShellFixture):
    def test_self_update_passes_no_push_to_installer(self):
        """TF-26 Conflict 2a: tokenfold-update.sh must pass --no-push to avoid lock collisions."""
        sha = "a" * 40
        argv_log = self.tmp / "installer-argv.log"
        api_uri, tar_uri = self._make_update_fixture(
            sha,
            f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > {json.dumps(str(argv_log))}\nexit 0\n",
        )
        proc = subprocess.run(
            [SH, str(UPDATER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "TOKENFOLD_UPDATE_API": api_uri,
                "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
            }),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(argv_log.exists(), "installer should have run")
        args = argv_log.read_text().splitlines()
        self.assertIn("--no-push", args)
        self.assertEqual((self.hooks_dir / ".client-sha").read_text(), sha)

    def test_live_lock_is_not_reclaimed_even_when_mtime_is_old(self):
        """TF-26 Conflict 3a: slow live update >10 min old must not be stolen."""
        sha = "b" * 40
        ran_marker = self.tmp / "installer-ran"
        api_uri, tar_uri = self._make_update_fixture(
            sha,
            f"#!/usr/bin/env bash\ntouch {json.dumps(str(ran_marker))}\nexit 0\n",
        )
        # Spawn a live process to hold the lock PID (no sleeps in the test thread).
        holder = subprocess.Popen(
            [PYTHON, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
        )
        def _cleanup_holder():
            if holder.stdin:
                holder.stdin.close()
            holder.terminate()
            holder.wait(timeout=5)
        self.addCleanup(_cleanup_holder)

        lock_dir = self.hooks_dir / ".update-lock"
        lock_dir.mkdir(parents=True)
        (lock_dir / "pid").write_text(f"{holder.pid}\n")
        old = 1_700_000_000  # far older than 10 min
        os.utime(lock_dir, (old, old))

        proc = subprocess.run(
            [SH, str(UPDATER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "TOKENFOLD_UPDATE_API": api_uri,
                "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
            }),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertFalse(ran_marker.exists(), "live lock holder must block second updater")
        self.assertTrue(lock_dir.exists(), "live lock must not be deleted")
        self.assertEqual((lock_dir / "pid").read_text().strip(), str(holder.pid))

    def test_lock_left_by_a_killed_updater_is_reclaimed_when_its_pid_is_reused(self):
        """A lock dir with a token comes from an updater that held the flock.
        This run holds the flock now, so that updater is gone: a live process
        with the same PID (after a reboot) must not stop updates for good."""
        sha = "2" * 40
        ran_marker = self.tmp / "installer-ran-reused-pid"
        api_uri, tar_uri = self._make_update_fixture(
            sha,
            f"#!/usr/bin/env bash\ntouch {json.dumps(str(ran_marker))}\nexit 0\n",
        )
        lock_dir = self.hooks_dir / ".update-lock"
        lock_dir.mkdir(parents=True)
        (lock_dir / "pid").write_text(f"{os.getpid()}\n")
        (lock_dir / "token").write_text("killed-updater\n")

        proc = subprocess.run(
            [SH, str(UPDATER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "TOKENFOLD_UPDATE_API": api_uri,
                "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
            }),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(ran_marker.exists(), "a reused PID must not wedge self-updates")
        self.assertFalse(lock_dir.exists())

    def test_dead_pid_lock_is_reclaimed_and_cleaned_up(self):
        """TF-26 Conflict 3b: lock held by a crashed (dead) PID is reclaimed cleanly."""
        sha = "c" * 40
        ran_marker = self.tmp / "installer-ran-dead"
        api_uri, tar_uri = self._make_update_fixture(
            sha,
            f"#!/usr/bin/env bash\ntouch {json.dumps(str(ran_marker))}\nexit 0\n",
        )
        dead = subprocess.Popen([PYTHON, "-c", "pass"])
        dead.wait(timeout=10)

        lock_dir = self.hooks_dir / ".update-lock"
        lock_dir.mkdir(parents=True)
        (lock_dir / "pid").write_text(f"{dead.pid}\n")
        (lock_dir / "token").write_text("dead-owner-token\n")

        proc = subprocess.run(
            [SH, str(UPDATER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "TOKENFOLD_UPDATE_API": api_uri,
                "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
            }),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(ran_marker.exists(), "dead-PID lock must be reclaimed")
        self.assertEqual((self.hooks_dir / ".client-sha").read_text(), sha)
        self.assertFalse(lock_dir.exists(), "reclaimed lock must be cleaned on exit")

    def test_exit_trap_does_not_delete_lock_owned_by_another_run(self):
        """TF-26 Conflict 3c: EXIT trap must verify lock ownership before rm -rf."""
        sha = "d" * 40
        lock_dir = self.hooks_dir / ".update-lock"
        installer_body = (
            "#!/usr/bin/env bash\n"
            f"rm -rf {json.dumps(str(lock_dir))}\n"
            f"mkdir -p {json.dumps(str(lock_dir))}\n"
            f"printf '%s\\n' '999999' > {json.dumps(str(lock_dir / 'pid'))}\n"
            f"printf '%s\\n' 'second-run-token' > {json.dumps(str(lock_dir / 'token'))}\n"
            "exit 0\n"
        )
        api_uri, tar_uri = self._make_update_fixture(sha, installer_body)

        proc = subprocess.run(
            [SH, str(UPDATER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "TOKENFOLD_UPDATE_API": api_uri,
                "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
            }),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(lock_dir.exists(), "EXIT trap must not delete another run's lock")
        self.assertEqual((lock_dir / "token").read_text().strip(), "second-run-token")

    def test_sigterm_exits_without_continuing_unlocked(self):
        """Review High #1: SIGTERM must clean up and exit non-zero, never continue unlocked."""
        sha = "e" * 40
        ran_marker = self.tmp / "installer-ran-sigterm"
        api_uri, tar_uri = self._make_update_fixture(
            sha,
            f"#!/usr/bin/env bash\ntouch {json.dumps(str(ran_marker))}\nexit 0\n",
        )
        bin_dir = self.tmp / "sigterm-bin"
        bin_dir.mkdir()
        lock_pid = self.hooks_dir / ".update-lock" / "pid"
        mock_curl = bin_dir / "curl"
        mock_curl.write_text(
            "#!/bin/sh\n"
            f"pid=$(cat {json.dumps(str(lock_pid))} 2>/dev/null || true)\n"
            "[ -n \"$pid\" ] && kill -TERM \"$pid\" 2>/dev/null || true\n"
            f"printf '%s' '[{{\"sha\":\"{sha}\"}}]'\n"
            "exit 0\n"
        )
        mock_curl.chmod(0o755)

        proc = subprocess.run(
            [SH, str(UPDATER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "TOKENFOLD_UPDATE_API": api_uri,
                "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
            }),
            timeout=30,
        )
        self.assertNotEqual(proc.returncode, 0, "SIGTERM must terminate updater non-zero")
        self.assertFalse(ran_marker.exists(), "updater must not run installer after SIGTERM")
        self.assertFalse((self.hooks_dir / ".client-sha").exists())
        self.assertFalse((self.hooks_dir / ".update-lock").exists())

    def test_concurrent_updaters_on_dead_lock_serialize_strictly(self):
        """Review High #2: concurrent updaters racing on a dead lock must run installer once."""
        sha = "f" * 40
        runs_log = self.tmp / "concurrent-runs.log"
        api_uri, tar_uri = self._make_update_fixture(
            sha,
            "#!/usr/bin/env bash\n"
            f"printf 'RUN\\n' >> {json.dumps(str(runs_log))}\n"
            "exit 0\n",
        )
        dead = subprocess.Popen([PYTHON, "-c", "pass"])
        dead.wait(timeout=10)
        lock_dir = self.hooks_dir / ".update-lock"
        lock_dir.mkdir(parents=True)
        (lock_dir / "pid").write_text(f"{dead.pid}\n")
        (lock_dir / "token").write_text("dead-concurrent\n")

        env = self._base_env({
            "TOKENFOLD_UPDATE_API": api_uri,
            "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
        })
        procs = [
            subprocess.Popen([SH, str(UPDATER_SRC)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
            for _ in range(4)
        ]
        for p in procs:
            _, err = p.communicate(timeout=30)
            self.assertEqual(p.returncode, 0, err)
        self.assertTrue(runs_log.exists())
        self.assertEqual(runs_log.read_text().splitlines(), ["RUN"])

    def test_pid_zero_in_lock_dir_is_reclaimed_not_wedged(self):
        """Review Medium #5: pid=0 in .update-lock/pid must never wedge self-updates."""
        sha = "1" * 40
        ran_marker = self.tmp / "installer-ran-pid0"
        api_uri, tar_uri = self._make_update_fixture(
            sha,
            f"#!/usr/bin/env bash\ntouch {json.dumps(str(ran_marker))}\nexit 0\n",
        )
        lock_dir = self.hooks_dir / ".update-lock"
        lock_dir.mkdir(parents=True)
        (lock_dir / "pid").write_text("0\n")
        (lock_dir / "token").write_text("zero-pid\n")

        proc = subprocess.run(
            [SH, str(UPDATER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "TOKENFOLD_UPDATE_API": api_uri,
                "TOKENFOLD_UPDATE_TARBALL_BASE": tar_uri,
            }),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(ran_marker.exists(), "pid=0 lock must be reclaimed")
        self.assertEqual((self.hooks_dir / ".client-sha").read_text(), sha)


class HookPushDebounceTest(_ShellFixture):
    def test_undebounced_stop_hook_updates_stamp_so_post_tool_use_debounces(self):
        """TF-26 Conflict 4: Stop/SessionEnd must stamp ~/.tokenfold-last-push."""
        self.config_dir.mkdir(parents=True)
        (self.config_dir / "notify-relay-url").write_text("https://tokenfold.example.test")
        (self.config_dir / "tokenfold-api-key").write_text("test-key")

        # Synchronous mock setsid so background spawn completes before subprocess.run returns.
        bin_dir = self.tmp / "sync-bin"
        bin_dir.mkdir()
        mock_setsid = bin_dir / "setsid"
        mock_setsid.write_text("#!/bin/sh\nexec \"$@\"\n")
        mock_setsid.chmod(0o755)

        first_marker = self.tmp / "first-push"
        first_stub = self.tmp / "push1.py"
        first_stub.write_text(
            f"import pathlib; pathlib.Path({str(first_marker)!r}).write_text('ran')\n"
        )
        second_marker = self.tmp / "second-push"
        second_stub = self.tmp / "push2.py"
        second_stub.write_text(
            f"import pathlib; pathlib.Path({str(second_marker)!r}).write_text('ran')\n"
        )

        path_with_sync = f"{bin_dir}:{os.environ['PATH']}"
        # 1. Stop / SessionEnd hook: TOKENFOLD_MIN_INTERVAL is UNSET.
        p1 = subprocess.run(
            [BASH, str(PUSH_WRAPPER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "PATH": path_with_sync,
                "TOKENFOLD_PUSH": str(first_stub),
                "TOKENFOLD_NO_UPDATE": "1",
            }),
            timeout=30,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        stamp = self.home / ".tokenfold-last-push"
        self.assertTrue(stamp.exists(), "undebounced hook must update ~/.tokenfold-last-push")
        self.assertTrue(stamp.read_text().strip().isdigit())

        # 2. Immediate PostToolUse hook with TOKENFOLD_MIN_INTERVAL=60 must debounce.
        p2 = subprocess.run(
            [BASH, str(PUSH_WRAPPER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "PATH": path_with_sync,
                "TOKENFOLD_PUSH": str(second_stub),
                "TOKENFOLD_MIN_INTERVAL": "60",
                "TOKENFOLD_NO_UPDATE": "1",
            }),
            timeout=30,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertFalse(
            second_marker.exists(),
            "PostToolUse immediately after Stop must be debounced",
        )

    def test_corrupted_stamp_file_recovers_cleanly(self):
        """Non-numeric ~/.tokenfold-last-push must not fail arithmetic."""
        self.config_dir.mkdir(parents=True)
        (self.config_dir / "notify-relay-url").write_text("https://tokenfold.example.test")
        (self.config_dir / "tokenfold-api-key").write_text("test-key")
        stamp = self.home / ".tokenfold-last-push"
        stamp.write_text("corrupted-stamp\n")

        bin_dir = self.tmp / "sync-bin-2"
        bin_dir.mkdir()
        mock_setsid = bin_dir / "setsid"
        mock_setsid.write_text("#!/bin/sh\nexec \"$@\"\n")
        mock_setsid.chmod(0o755)
        marker = self.tmp / "recovered-push"
        stub = self.tmp / "push_recover.py"
        stub.write_text(f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ok')\n")

        proc = subprocess.run(
            [BASH, str(PUSH_WRAPPER_SRC)],
            capture_output=True,
            text=True,
            env=self._base_env({
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "TOKENFOLD_PUSH": str(stub),
                "TOKENFOLD_MIN_INTERVAL": "60",
                "TOKENFOLD_NO_UPDATE": "1",
            }),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Stamp is rewritten synchronously only when not debounced.
        self.assertTrue(stamp.read_text().strip().isdigit())
        self.assertGreater(int(stamp.read_text().strip()), 1_700_000_000)

    def test_cleanup_only_rejects_mutually_exclusive_flags(self):
        for flag in ("--verify-only", "--watch"):
            with self.subTest(flag=flag):
                proc = subprocess.run(
                    [BASH, str(INSTALLER_SRC), "--cleanup-only", flag],
                    capture_output=True,
                    text=True,
                    env=self._base_env(),
                    timeout=30,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("--cleanup-only", proc.stderr)


if __name__ == "__main__":
    unittest.main()
