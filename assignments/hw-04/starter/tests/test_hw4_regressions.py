"""Offline regression tests: no pretrained weights or real dataset required."""
import json
import random
import shutil
from zipfile import ZipFile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
from PIL import Image

from homework.generate_qa import extract_kart_objects, generate_qa_pairs
from homework.generate_captions import generate_caption
from homework.build_training_data import build, balanced
from homework.training_utils import answer_labels, pad_images, multi_positive_loss
from homework.clip import CLIP, clip_data_collator
from homework.finetune import custom_data_collator
from run_hw4 import verify_grade, create_submission
import run_hw4


def metadata():
    # 600x400 detection coordinates. ID 1 is the center, not ID 0.
    return {"kart_names": ["tux", "gnu", "nolok", "beastie"],
            "track": "test_track",
            "detections": [[[1,0,40,40,120,120],
                            [1,1,260,160,340,240],
                            [1,2,440,280,520,360],
                            [1,3,610,0,700,80],
                            [2,0,0,0,600,400],
                            [1,0,40,40,120,120]]]}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "00001_info.json"
        self.path.write_text(json.dumps(metadata()))

    def test_center_visibility_and_answers(self):
        karts = extract_kart_objects(str(self.path), 0)
        self.assertEqual(len(karts), 3)
        self.assertEqual([k["kart_name"] for k in karts if k["is_center_kart"]], ["gnu"])
        qa = {q["question"]:q["answer"] for q in generate_qa_pairs(str(self.path),0)}
        expected = {"What kart is the ego car?":"gnu",
                    "What track is this?":"test_track",
                    "How many karts are there in the scenario?":"3",
                    "Is tux in front of or behind the ego car?":"front",
                    "Is nolok in front of or behind the ego car?":"back",
                    "Where is tux relative to the ego car?":"front and left",
                    "Where is nolok relative to the ego car?":"back and right",
                    "How many karts are behind the ego car?":"1",
                    "How many karts are in front of the ego car?":"1",
                    "How many karts are to the left of the ego car?":"1",
                    "How many karts are to the right of the ego car?":"1"}
        for q,a in expected.items():
            self.assertEqual(qa[q], a, q)

    def test_caption_vocabulary(self):
        self.assertEqual(set(generate_caption(str(self.path),0)),
                         {"gnu is the ego car.", "The track is test_track.",
                          "There are 3 karts in the scene.", "tux is left of the ego car.",
                          "tux is in front of the ego car.", "nolok is right of the ego car.",
                          "nolok is behind the ego car."})

    def test_bad_view_and_incomplete_detection(self):
        for view in (-1,1):
            with self.assertRaises(ValueError):
                extract_kart_objects(str(self.path),view)
        invalid = metadata()
        invalid["detections"][0].append([1,0,1])
        self.path.write_text(json.dumps(invalid))
        with self.assertRaises(ValueError):
            extract_kart_objects(str(self.path),0)

    def test_training_only_and_complete_positives(self):
        for split in ("train","valid"):
            directory = self.root/split
            directory.mkdir()
            (directory/"00001_info.json").write_text(json.dumps(metadata()))
            Image.new("RGB",(150,100)).save(directory/"00001_00_im.jpg")
        build(str(self.root), frames=0, qa_limit=100, caption_limit=1)
        qa = json.loads((self.root/"train/generated_qa_pairs.json").read_text())
        caps = json.loads((self.root/"train/generated_captions.json").read_text())
        self.assertTrue(qa)
        self.assertTrue(all(x["image_file"].startswith("train/") for x in qa+caps))
        self.assertEqual(len(caps),1)
        self.assertEqual(len(caps[0]["positive_captions"]),7)
        self.assertIn(caps[0]["caption"],caps[0]["positive_captions"])
        self.assertFalse((self.root/"valid/generated_qa_pairs.json").exists())

    def test_balanced_deterministic(self):
        rows = [{"kind":kind,"answer":a,"i":i}
                for kind in ("ego","count") for a in ("a","b") for i in range(10)]
        args = (rows,8,lambda x:x["kind"],lambda x:x["answer"])
        result = balanced(*args,random.Random(3))
        self.assertEqual(result,balanced(*args,random.Random(3)))
        self.assertEqual(len(result),8)
        self.assertEqual(sum(x["kind"]=="ego" for x in result),4)
        self.assertEqual(sum(x["answer"]=="a" for x in result),4)


class TrainingContractTests(unittest.TestCase):
    def test_answer_only(self):
        tokenizer = SimpleNamespace(decode=lambda ids, **kw:"gnu" if ids.tolist()==[7,8,9] else "wrong")
        labels = answer_labels(torch.tensor([1,2,3,7,8,9,0]),torch.tensor([1,1,1,1,1,1,0]),
                               torch.tensor([1,2,3]),tokenizer,"gnu")
        self.assertEqual(labels.tolist(),[-100,-100,-100,7,8,9,-100])
        with self.assertRaises(ValueError):
            answer_labels(torch.tensor([1,2,3,7]),torch.ones(4),torch.tensor([1,2,3]),tokenizer,"gnu")

    def test_vlm_collator_padding_and_masks(self):
        features = [{"input_ids":torch.tensor([1,2,3]),"attention_mask":torch.ones(3,dtype=torch.long),
                     "labels":torch.tensor([-100,2,3]),"pad_token_id":0,
                     "pixel_values":torch.ones(1,3,4,6),"pixel_attention_mask":torch.ones(1,4,6,dtype=torch.bool)},
                    {"input_ids":torch.tensor([1,4]),"attention_mask":torch.ones(2,dtype=torch.long),
                     "labels":torch.tensor([-100,4]),"pad_token_id":0,
                     "pixel_values":torch.ones(1,3,2,3),"pixel_attention_mask":None}]
        batch = custom_data_collator(features)
        self.assertEqual(batch["pixel_values"].shape,(2,1,3,4,6))
        self.assertEqual(batch["pixel_attention_mask"][1].sum().item(),6)
        self.assertEqual(batch["labels"][1].tolist(),[-100,4,-100])
        self.assertEqual(batch["attention_mask"][1].tolist(),[1,1,0])
        self.assertEqual(batch["input_ids"][1].tolist(),[1,4,0])

    def test_clip_multi_positive_and_gradients(self):
        features = [{"input_ids":torch.tensor([1,2]),"attention_mask":torch.ones(2,dtype=torch.long),
                     "pixel_values":torch.zeros(3,8,8),"pad_token_id":0,
                     "caption":c,"positives":p}
                    for c,p in [("a",{"a","b"}),("b",{"b"})]]
        batch = clip_data_collator(features)
        self.assertEqual(batch["labels"].tolist(),[[1,1],[0,1]])
        x = torch.randn(2,4,requires_grad=True)
        y = torch.randn(2,4,requires_grad=True)
        scale = torch.tensor(2.,requires_grad=True)
        loss = multi_positive_loss((x,y,scale),batch["labels"])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for v in (x,y,scale):
            self.assertTrue(torch.isfinite(v.grad).all())
        with self.assertRaises(ValueError):
            multi_positive_loss((x,y,scale),torch.ones(3,3))
        with self.assertRaises(ValueError):
            multi_positive_loss((x,y,scale),torch.zeros(2,2))

    def test_perfect_pair_loss(self):
        x = torch.eye(3)
        self.assertLess(multi_positive_loss((x,x,torch.tensor(20.)),torch.eye(3)).item(),1e-5)

    def test_clip_forward_and_projection_roundtrip(self):
        class Vision(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=4)
                self.weight = nn.Parameter(torch.ones(4))
            def forward(self,pixel_values,**kwargs):
                return SimpleNamespace(last_hidden_state=self.weight[None,None,:].expand(len(pixel_values),9,4))
        class Text(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=4)
                self.emb = nn.Embedding(16,4)
            def forward(self,input_ids,**kwargs):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))
        model = CLIP(Vision(),Text(),proj_dim=8)
        image = torch.randn(2,3,8,8)
        text = torch.tensor([[1,2,0],[3,4,5]])
        mask = torch.tensor([[1,1,0],[1,1,1]])
        outputs = model(image,text,mask)
        self.assertEqual(outputs[0].shape,(2,8))
        self.assertEqual(outputs[1].shape,(2,8))
        self.assertTrue(torch.allclose(outputs[0].norm(dim=-1),torch.ones(2),atol=1e-5))
        self.assertTrue(torch.allclose(outputs[1].norm(dim=-1),torch.ones(2),atol=1e-5))
        multi_positive_loss(outputs,torch.eye(2)).backward()
        self.assertIsNotNone(model.image_projection.weight.grad)
        self.assertIsNotNone(model.text_projection.weight.grad)
        with tempfile.TemporaryDirectory() as temp:
            before = model.image_projection.weight.detach().clone()
            model.save_pretrained(temp)
            with torch.no_grad():
                model.image_projection.weight.zero_()
            model.load_pretrained(temp)
            self.assertTrue(torch.equal(model.image_projection.weight,before))


class SubmissionTests(unittest.TestCase):
    def test_compact_bundle_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy2(Path(run_hw4.__file__).parent/"bundle.py",root/"bundle.py")
            hw = root/"homework"
            hw.mkdir()
            (hw/"__init__.py").write_text("# stub")
            for name in ("vlm_model","clip_model"):
                model = hw/name
                model.mkdir()
                for f in ("adapter_config.json","adapter_model.safetensors"):
                    (model/f).write_bytes(b"fake checkpoint")
                (model/"checkpoint-100").mkdir()
                (model/"checkpoint-100"/"optimizer.pt").write_bytes(b"ignore")
            projection = hw/"clip_model/additional_weights.pt"
            projection.write_bytes(b"fake projection")
            with patch.object(run_hw4,"ROOT",root):
                out = create_submission("testid")
                with ZipFile(out) as z:
                    files = {n for n in z.namelist() if not n.endswith("/")}
                    self.assertEqual(files,{"homework/__init__.py","homework/vlm_model/adapter_config.json",
                        "homework/vlm_model/adapter_model.safetensors","homework/clip_model/adapter_config.json",
                        "homework/clip_model/adapter_model.safetensors","homework/clip_model/additional_weights.pt"})
                projection.unlink()
                with self.assertRaises(FileNotFoundError):
                    create_submission("testid")

    def test_grader_score_gate(self):
        log = "[INFO] Testing accuracy is: 0.700000\n[INFO] Testing accuracy is: 0.850000\n[INFO] Total 105 / 100"
        self.assertEqual(verify_grade(log,0,105),105)
        for bad,code in [(log.replace("105 /","49 /"),0),(log,1),(log+"\n[ERROR    00:00] OOM",0),
                         ("Total 105 / 100",0),(log+"\nTraceback (most recent call last)",0)]:
            with self.assertRaises(RuntimeError):
                verify_grade(bad,code,105)


if __name__ == "__main__":
    unittest.main()
