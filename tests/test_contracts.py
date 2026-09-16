import json
from pathlib import Path
import tempfile
import unittest
import contextlib
import io
import numpy as np
from PIL import Image
import torch
from saaf.data import TrainingPairs, load_rows
from saaf.checkpoints import load_detector
from saaf.models import TCLNameConditionedPseudoStudent
from saaf.metrics import metrics


class Contracts(unittest.TestCase):
    def test_train_evaluate_predict_pipeline(self):
        from saaf.train import main as train
        from saaf.evaluate import main as evaluate
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix="saaf_pipeline_") as directory:
            root=Path(directory)
            mapping={"class_to_id":{"source":1,"target":2}}
            (root/"classes.json").write_text(json.dumps(mapping))
            torch.save({"text_features":torch.randn(3,512),"class_to_id":mapping["class_to_id"]},root/"table.pth")
            config={"image_size":16,"batch_size":2,"epochs":1,"lr":5e-5,"weight_decay":1e-4,
                    "num_workers":0,"base":4,"grad_clip":1.0,"log_interval":20,"teacher_threshold":0.25,
                    "sem_weight":0.5,"seed":0,"variant":"conditioned","pos_weight":0.35,"neg_weight":0.65,"dice_weight":0.5}
            (root/"config.json").write_text(json.dumps(config))
            rng=np.random.default_rng(11)
            rows=[]
            for split in ("train","val","test"):
                for index in range(2):
                    name=f"{split}_{index}"
                    for time in (1,2):
                        Image.fromarray(rng.integers(0,255,(16,16,3),dtype=np.uint8)).save(root/f"{name}_{time}.png")
                    mask=np.zeros((16,16),dtype=np.uint8)
                    mask[4:12,4:12]=255
                    folder=root/"pseudo"/name
                    folder.mkdir(parents=True)
                    Image.fromarray(mask).save(folder/"change_score.png")
                    Image.fromarray(mask).save(root/f"{name}_gt.png")
                    rows.append({"image_id":name,"split":split,"i1":f"{name}_1.png","i2":f"{name}_2.png",
                                 "source":"source","target":"target","change_mask":f"{name}_gt.png"})
            manifest=root/"manifest.json"
            manifest.write_text(json.dumps(rows))
            with contextlib.redirect_stdout(io.StringIO()):
                train(["--config",str(root/"config.json"),"--manifest",str(manifest),"--class-map",str(root/"classes.json"),
                       "--pseudo-root",str(root/"pseudo"),"--text-table",str(root/"table.pth"),"--output",str(root/"trained"),"--device","cpu"])
                common=["--manifest",str(manifest),"--class-map",str(root/"classes.json"),"--checkpoint",str(root/"trained/best.pth"),
                        "--variant","conditioned","--image-size","16","--expected-count","2","--device","cpu"]
                evaluate(common+["--out-root",str(root/"eval")])
                # Prediction succeeds even when the GT paths cannot be opened.
                for row in rows:
                    row["change_mask"]="missing_mask.png"
                manifest.write_text(json.dumps(rows))
                evaluate(common+["--out-root",str(root/"predict"),"--predict-only"])
            summary=json.loads((root/"eval/summary_metrics.json").read_text())
            self.assertEqual((summary["num_samples"],summary["num_failed"]),(2,0))
            self.assertEqual(len(list((root/"predict").glob("*/pred_binary.png"))),2)

    def test_training_never_reads_ground_truth_and_missing_scores_fail(self):
        with tempfile.TemporaryDirectory(prefix="saaf_test_") as directory:
            root=Path(directory)
            Image.fromarray(np.zeros((8,8,3),dtype=np.uint8)).save(root/"a.png")
            Image.fromarray(np.ones((8,8,3),dtype=np.uint8)*127).save(root/"b.png")
            mapping={"class_to_id":{"source":1,"target":2}}
            row={"zone":"fixture","image_id":"1","split":"train","i1":"a.png","i2":"b.png",
                 "source":"source","target":"target","change_mask":"DOES_NOT_EXIST.png"}
            (root/"manifest.json").write_text(json.dumps([row]))
            with self.assertRaises(FileNotFoundError):
                TrainingPairs(root/"manifest.json",mapping,root/"pseudo","train",8)
            folder=root/"pseudo/fixture_1"
            folder.mkdir(parents=True)
            Image.fromarray(np.full((8,8),255,dtype=np.uint8)).save(folder/"change_score.png")
            data=TrainingPairs(root/"manifest.json",mapping,root/"pseudo","train",8)
            sample=data[0]
            self.assertEqual(tuple(sample["image"].shape),(9,8,8))
            torch.testing.assert_close(sample["image"][6:],(sample["image"][3:6]-sample["image"][:3]).abs())
            self.assertEqual(float(sample["score"].min()),1.0)

    def test_checkpoint_cannot_silently_change_variant_or_class_order(self):
        with tempfile.TemporaryDirectory(prefix="saaf_test_") as directory:
            path=Path(directory)/"fixture.pth"
            model=TCLNameConditionedPseudoStudent(torch.randn(3,512),3,base=4)
            mapping={"class_to_id":{"source":1,"target":2}}
            torch.save({"model":model.state_dict(),"class_map":mapping,"saaf_variant":"conditioned"},path)
            load_detector(path,"conditioned",class_map=mapping)
            with self.assertRaises(ValueError):
                load_detector(path,"plain",class_map=mapping)
            with self.assertRaises(ValueError):
                load_detector(path,"conditioned",class_map={"class_to_id":{"target":1,"source":2}})

    def test_empty_mask_protocol(self):
        empty=np.zeros((2,2),dtype=bool)
        foreground=np.ones((2,2),dtype=bool)
        self.assertEqual(metrics(empty,empty)[:4],(1.0,)*4)
        self.assertEqual(metrics(foreground,empty)[:4],(0.0,)*4)
        self.assertEqual(metrics(empty,foreground)[:4],(0.0,)*4)


if __name__=="__main__":
    unittest.main()
