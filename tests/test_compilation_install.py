import contextlib
import io
import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / 'work_dirs/test_compilation_install'
TMP.mkdir(parents=True, exist_ok=True)
from core import promptbank_compiler as rebuild


class CompilationInstallTests(unittest.TestCase):
    def test_matching_search_output_installs_without_an_existing_final_file(self):
        with tempfile.TemporaryDirectory(dir=TMP) as raw:
            work = Path(raw)
            selected, final = work / 'searched.txt', work / 'final/compiled.txt'
            selected.write_bytes(b'a,b\nc\n')
            with contextlib.redirect_stdout(io.StringIO()):
                certificate = rebuild.finish_compilation(selected, final, work, {}, rebuild.sha256(selected))
            self.assertEqual(final.read_bytes(), selected.read_bytes())
            self.assertTrue(certificate['installed'])

    def test_mismatch_is_not_installed(self):
        with tempfile.TemporaryDirectory(dir=TMP) as raw:
            work = Path(raw)
            selected, final = work / 'searched.txt', work / 'final.txt'
            selected.write_bytes(b'new\n')
            with self.assertRaisesRegex(RuntimeError, 'no file was installed'):
                rebuild.finish_compilation(selected, final, work, {}, '0' * 64)
            self.assertFalse(final.exists())
            self.assertFalse(json.loads((work / 'rebuild_certificate.json').read_text())['installed'])

    def test_mismatch_preserves_an_existing_output(self):
        with tempfile.TemporaryDirectory(dir=TMP) as raw:
            work = Path(raw)
            selected, final = work / 'searched.txt', work / 'existing.txt'
            selected.write_bytes(b'new\n')
            final.write_bytes(b'existing\n')
            with self.assertRaises(RuntimeError):
                rebuild.finish_compilation(selected, final, work, {}, '0' * 64)
            self.assertEqual(final.read_bytes(), b'existing\n')

    def test_isaid_search_installs_only_hash_matching_output(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            fixture = (ROOT / 'calibrated_prompts/final_promptbank/cls_isaid.txt').read_bytes()
            source = directory / 'source'
            shutil.copytree(ROOT / 'calibrated_prompts/recovery_inputs', source / 'calibrated_prompts/recovery_inputs')

            def select(command, **kwargs):
                self.assertTrue(kwargs['check'])
                self.assertEqual(kwargs['env']['ISAID_ROOT'], str(directory))
                Path(command[command.index('--output_exp') + 1]).write_bytes(fixture)

            with patch('core.promptbank_compiler.subprocess.run', side_effect=select), patch.dict(
                'os.environ', {'SAM3_CHECKPOINT': '/model/sam3.pt', 'SAM3_BPE_PATH': '/model/bpe.gz'}
            ), contextlib.redirect_stdout(io.StringIO()):
                result = rebuild.compile_promptbank(
                    'isaid', directory / 'img_dir/train', work_dir=directory / 'work', repo=source
                )
            self.assertTrue(result['installed'])
            self.assertTrue(result['matches_frozen_promptbank'])
            self.assertTrue(result['validation_images_used'])


if __name__ == '__main__':
    unittest.main()
