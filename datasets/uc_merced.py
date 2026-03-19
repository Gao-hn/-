import json
from dassl.data.datasets import DATASET_REGISTRY, Datum, DatasetBase

@DATASET_REGISTRY.register()
class UCMerced(DatasetBase):
    def __init__(self, cfg):
        # 加上了 /root 前缀
        self.split_path = "/root/autodl-tmp/NLPrompt/datasets/uc_merced_split.json"
        
        with open(self.split_path, "r") as f:
            splits = json.load(f)

        train = [Datum(**item) for item in splits["train"]]
        val = [Datum(**item) for item in splits["val"]]
        test = [Datum(**item) for item in splits["test"]]

        super().__init__(train_x=train, val=val, test=test)
