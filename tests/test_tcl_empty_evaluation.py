import ast
from pathlib import Path
import unittest
import warnings
from unittest.mock import Mock
import numpy as np
import torch


class EmptyTCLEvaluationTests(unittest.TestCase):
    def test_no_benchmark_tasks_produces_no_fabricated_or_nan_metric(self):
        source=Path(__file__).resolve().parents[1]/'third_party/tcl/main.py'
        tree=ast.parse(source.read_text())
        function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='evaluate')
        namespace={'torch':torch,'np':np,'get_logger':Mock()}
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
        model=Mock()
        with warnings.catch_warnings():
            warnings.simplefilter('error',RuntimeWarning)
            result=namespace['evaluate'](None,model,{})
        self.assertEqual(result,{})
        model.eval.assert_called_once_with()
        model.train.assert_called_once_with()


if __name__=='__main__': unittest.main()
