import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trade_ideas.core import env_crypto


@unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
class EnvCryptoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = Path(self.tmp.name) / ".env"
        self.env.write_bytes(b"# keys\r\nGEMINI_API_KEY=AIza-test\r\nSMTP_HOST=smtp.gmail.com\r\n"
                             b"SMTP_PASSWORD=\"abcd efgh ijkl mnop\"\r\nYOUTUBE_CLIENT_SECRET_2=s2\r\nEMPTY_TOKEN=\r\n")

    def test_round_trip(self):
        sealed = env_crypto.encrypt("p@ss wörd")
        self.assertTrue(sealed.startswith("dpapi:"))
        self.assertNotIn("p@ss", sealed)
        self.assertEqual(env_crypto.decrypt(sealed), "p@ss wörd")
        self.assertEqual(env_crypto.decrypt("plain"), "plain")  # plain values pass through

    def test_encrypt_rewrites_only_secret_values_and_keeps_the_rest(self):
        changed = env_crypto.rewrite(self.env, None, to_encrypted=True)
        self.assertEqual(changed, ["GEMINI_API_KEY", "SMTP_PASSWORD", "YOUTUBE_CLIENT_SECRET_2"])
        raw = self.env.read_bytes()
        self.assertNotIn(b"AIza-test", raw)
        self.assertNotIn(b"abcd efgh", raw)
        self.assertIn(b"# keys\r\n", raw)  # comments and CRLF line endings kept
        self.assertIn(b"SMTP_HOST=smtp.gmail.com\r\n", raw)  # not a secret: left readable
        self.assertEqual(dict(env_crypto.status(self.env))["SMTP_PASSWORD"], "encrypted")
        self.assertEqual(env_crypto.rewrite(self.env, None, to_encrypted=True), [])  # already done: nothing changes
        env_crypto.rewrite(self.env, ["SMTP_PASSWORD"], to_encrypted=False)
        self.assertIn(b"SMTP_PASSWORD=abcd efgh ijkl mnop\r\n", self.env.read_bytes())

    def test_the_app_sees_plain_values_and_never_a_damaged_one(self):
        with patch.dict(os.environ, {"T_GOOD": env_crypto.encrypt("secret"), "T_BAD": "dpapi:AAAA"}, clear=False):
            failed = env_crypto.decrypt_environ()
            self.assertEqual(os.environ["T_GOOD"], "secret")
            self.assertEqual((failed, os.environ["T_BAD"]), (["T_BAD"], ""))


if __name__ == "__main__":
    unittest.main()
