import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from saaf import adapt


class AdaptSmokeTests(unittest.TestCase):
    def test_smoke_overrides_are_explicit_and_default_command_is_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); data=root/'data'; data.mkdir()
            (data/'tdbi-train-000000.tar').write_bytes(b'test shard placeholder')
            cp=root/'init.pth'; torch.save({'model':{'weight':torch.ones(1)}},cp)
            args=['--webdataset',str(data),'--num-image-text-pairs','8','--initial-checkpoint',str(cp),'--output',str(root/'out')]
            with patch.object(adapt.subprocess,'run') as runner:
                adapt.main(args)
                normal=runner.call_args.args[0]
                self.assertNotIn('train.total_steps=2',normal)
                adapt.main(args+['--smoke-test'])
                smoke=runner.call_args.args[0]
                self.assertEqual(smoke[:len(normal)],normal)
                for entry in ['train.total_steps=2','train.warmup_steps=1','evaluate.eval_freq=2','data.batch_size=2','data.num_workers=0']:
                    self.assertIn(entry,smoke)

    def test_smoke_rejects_checkpoint_that_would_restore_an_old_step(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); (root/'tdbi-train-000000.tar').touch()
            cp=root/'resume.pth'; torch.save({'model':{},'optimizer':{},'lr_scheduler':{},'step':8000},cp)
            with patch.object(adapt.subprocess,'run') as runner, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    adapt.main(['--webdataset',str(root),'--num-image-text-pairs','8','--initial-checkpoint',str(cp),'--output',str(root/'out'),'--smoke-test'])
                self.assertEqual(error.exception.code,2)
                runner.assert_not_called()


if __name__=='__main__': unittest.main()
