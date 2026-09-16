"""Regression coverage for TCL's non-chainable eval() implementation."""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
from saaf import text_table


class LegacyTCL(nn.Module):
    def __init__(self):
        super().__init__()
        self.clip_text_encoder = nn.Linear(2, 512, bias=False)

    def train(self, mode=True):
        super().train(mode)
        self.clip_text_encoder.eval()
        # The original TCL implementation has no return statement.


class TextTableTests(unittest.TestCase):
    def test_export_keeps_model_when_eval_returns_none(self):
        model = LegacyTCL()
        self.assertIsNone(model.to('cpu').eval())
        model.train()
        observed_prompts = []

        def tokenizer(prompts):
            observed_prompts.extend(prompts)
            return torch.tensor([[1., 0.], [0., 1.], [1., 1.]])

        builder = types.ModuleType('datasets.builder')
        builder.build_text_transform = lambda: tokenizer
        models = types.ModuleType('models')
        models.build_model = lambda config: model
        omega = types.ModuleType('omegaconf')
        omega.OmegaConf = types.SimpleNamespace(load=lambda path: types.SimpleNamespace(model={}))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mapping = {'class_to_id': {'target': 2, 'source': 1}}
            classes = root / 'classes.json'
            classes.write_text(json.dumps(mapping))
            checkpoint = root / 'tcl.pth'
            torch.save({'model': model.state_dict()}, checkpoint)
            with patch.dict(sys.modules, {'datasets.builder': builder, 'models': models, 'omegaconf': omega}), \
                 patch.object(text_table, 'inference_module'), \
                 patch.object(text_table, 'working_directory', lambda root: contextlib.nullcontext()):
                table = text_table.build_table(classes, checkpoint, 'cpu')
            self.assertFalse(model.training)
            self.assertFalse(model.clip_text_encoder.training)
            self.assertEqual(observed_prompts, ['aerial image of background', 'aerial image of source', 'aerial image of target'])
            self.assertEqual(table['class_to_id'], mapping['class_to_id'])
            self.assertEqual(tuple(table['text_features'].shape), (3, 512))
            self.assertFalse(table['text_features'].requires_grad)
            torch.testing.assert_close(table['text_features'].norm(dim=1), torch.ones(3))


if __name__ == '__main__':
    unittest.main()
