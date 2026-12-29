"""Exercise shutdown without touching real processes or GPUs."""
import unittest
from unittest.mock import patch

from common import lmcache_control as ctl


class ControlTests(unittest.TestCase):
    def test_identity(self):
        args = ["python3", ctl.CLI, "server", "--host", "127.0.0.1",
                "--port", ctl.MP, "--http-host", "127.0.0.1", "--http-port", ctl.HTTP]
        self.assertTrue(ctl.matches(args))
        self.assertFalse(ctl.matches(args[:-1] + ["0"]))
        self.assertFalse(ctl.matches(["python3", "unrelated"] + args[2:]))

    def test_refuse(self):
        for servers, engines in [([], []), ([1, 2], []), ([1], [2])]:
            with self.assertRaises(SystemExit):
                ctl.stop(servers, engines, True)

    def test_signals(self):
        for logged, force, events, expected in [
            (False, True, [], []), (True, False, [True], [15]),
            (True, False, [False], [15]), (True, True, [False, True], [15, 9])
        ]:
            with (
                self.subTest(expected=expected, events=events),
                patch.object(ctl, "os") as os_mock,
                patch.object(ctl, "signal", SIGTERM=15, SIGKILL=9) as signals,
                patch.object(ctl, "select") as poller,
                patch.object(ctl, "log_for", return_value=logged),
                patch.object(ctl, "cmdline"),
                patch.object(ctl, "matches", return_value=True)
            ):
                os_mock.pidfd_open.return_value = 42
                poller.poll.return_value.poll.side_effect = events
                if not logged or not events[-1]:
                    with self.assertRaises(SystemExit):
                        ctl.stop([100], [], force)
                else:
                    ctl.stop([100], [], force)
                self.assertEqual([c.args for c in signals.pidfd_send_signal.call_args_list],
                                 [(42, sig) for sig in expected])
                os_mock.close.assert_called_once_with(42)


if __name__ == "__main__":
    unittest.main()
