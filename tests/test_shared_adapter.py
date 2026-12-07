import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

from scripts import shared_adapter
from scripts.shared_adapter import export_adapter, install_adapter, read_archive

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


class SharedAdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "var/local-runs/20261208T000000000000Z"
        (self.run / "adapter").mkdir(parents=True)
        (self.run / "data").mkdir()
        (self.run / "adapter/adapter_config.json").write_text(json.dumps({"r": 16, "base_model_name_or_path": "/home/someone/private/base"}))
        (self.run / "adapter/adapter_model.safetensors").write_bytes(b"weights")
        (self.run / "data/manifest.json").write_text('{"kind": "synthetic-development-training"}')
        self.config = {"backend": "transformers", "model_repo": "Qwen/Qwen2.5-0.5B-Instruct", "model_revision": REVISION,
                       "model_path": "/home/someone/private/path", "adapter_path": str(self.run / "adapter"),
                       "quantization": "none", "tasks": ["recommend", "sentence"], "recommend_prompt": 2,
                       "lora": {"rank": 16}, "trained_at": "2026-12-08T00:00:00+00:00", "run_dir": str(self.run)}
        self.write_config()

    def write_config(self, **changes):
        (self.run / "model.json").write_text(json.dumps(dict(self.config, **changes)))

    def test_export_round_trip_keeps_no_local_paths(self):
        archive = export_adapter(self.run, self.root / "a.zip")
        manifest, files = read_archive(archive)
        self.assertEqual(manifest["recommend_prompt"], 2)
        self.assertEqual(manifest["tasks"], ["recommend", "sentence"])
        self.assertEqual(files["adapter/adapter_model.safetensors"], b"weights")
        self.assertEqual(json.loads(files["adapter/adapter_config.json"])["base_model_name_or_path"],
                         "Qwen/Qwen2.5-0.5B-Instruct")
        text = json.dumps(manifest) + files["adapter/adapter_config.json"].decode()
        self.assertNotIn("/home/someone", text)
        self.assertNotIn(str(self.root), text)

    def test_only_cpu_transformers_adapters_are_exported(self):
        for changes in ({"backend": "mlx"}, {"quantization": "4bit"}):
            self.write_config(**changes)
            with self.assertRaises(ValueError):
                export_adapter(self.run, self.root / "b.zip")

    def rewrite(self, archive, edit):
        with zipfile.ZipFile(archive) as source:
            members = {name: source.read(name) for name in source.namelist()}
        edit(members)
        with zipfile.ZipFile(archive, "w") as target:
            for name, data in members.items():
                target.writestr(name, data)

    def test_damaged_or_unexpected_archives_are_rejected(self):
        def manifest_edit(**changes):
            def edit(members):
                manifest = json.loads(members["manifest.json"])
                manifest.update(changes)
                members["manifest.json"] = json.dumps(manifest).encode()
            return edit
        edits = [lambda m: m.update({"adapter/adapter_model.safetensors": b"changed"}),
                 lambda m: m.update({"../evil.py": b"x"}),
                 lambda m: m.pop("data-manifest.json"),
                 manifest_edit(model_repo="someone/remote-code-model"),
                 manifest_edit(model_revision="main"),
                 manifest_edit(recommend_prompt=3),
                 manifest_edit(tasks=["sentence"]),
                 manifest_edit(format="other")]
        for number, edit in enumerate(edits):
            archive = export_adapter(self.run, self.root / f"bad{number}.zip")
            self.rewrite(archive, edit)
            with self.assertRaises(ValueError, msg=number):
                read_archive(archive)

    def install(self, archive, validate):
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = lambda *args, **kwargs: str(self.root / "base")
        with patch.object(shared_adapter, "ROOT", self.root), patch.dict(sys.modules, {"huggingface_hub": hub}), \
                patch.object(shared_adapter, "validate_installed", side_effect=validate):
            return install_adapter(archive)

    def test_install_validates_then_activates_and_keeps_a_backup(self):
        archive = export_adapter(self.run, self.root / "a.zip")
        active = self.root / "var/active-model.json"
        active.write_text('{"previous": true}')
        config = self.install(archive, lambda config: ["rice"])
        self.assertEqual(json.loads(active.read_text())["adapter_path"], config["adapter_path"])
        self.assertEqual(config["recommend_prompt"], 2)
        self.assertEqual(config["model_path"], str(self.root / "base"))
        self.assertEqual((Path(config["adapter_path"]) / "adapter_model.safetensors").read_bytes(), b"weights")
        backups = list((self.root / "var").glob("active-model.*.backup.json"))
        self.assertEqual([json.loads(b.read_text()) for b in backups], [{"previous": True}])

    def test_failed_check_changes_nothing(self):
        archive = export_adapter(self.run, self.root / "a.zip")
        active = self.root / "var/active-model.json"
        active.write_text('{"previous": true}')

        def fail(config):
            raise RuntimeError("no valid recommendation")
        with self.assertRaises(RuntimeError):
            self.install(archive, fail)
        self.assertEqual(json.loads(active.read_text()), {"previous": True})
        self.assertEqual(list((self.root / "var/local-runs").glob("shared-*")), [])


if __name__ == "__main__":
    unittest.main()
