import torch
import torchvision.transforms as T
from tabulate import tabulate
from torch.utils.data import Dataset as TorchDataset

from dassl.utils import read_image

from .datasets import build_dataset
from .samplers import build_sampler
from .transforms import INTERPOLATION_MODES, build_transform
import random
from PIL import Image
import numpy as np


def build_data_loader(
    cfg,
    sampler_type="SequentialSampler",
    data_source=None,
    batch_size=64,
    n_domain=0,
    n_ins=2,
    tfm=None,
    is_train=True,
    dataset_wrapper=None
):
    # Build sampler
    sampler = build_sampler(
        sampler_type,
        cfg=cfg,
        data_source=data_source,
        batch_size=batch_size,
        n_domain=n_domain,
        n_ins=n_ins
    )

    if dataset_wrapper is None:
        dataset_wrapper = DatasetWrapper

    # Build data loader
    data_loader = torch.utils.data.DataLoader(
        dataset_wrapper(cfg, data_source, transform=tfm, is_train=is_train),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        drop_last=is_train and len(data_source) >= batch_size,
        pin_memory=(torch.cuda.is_available() and cfg.USE_CUDA)
    )
    if len(data_loader) == 0:
        print("Data loader is empty! Check if data is loaded correctly.")
    else:
        print(f"Data loader size: {len(data_loader)}")

    assert len(data_loader) > 0

    return data_loader


class DataManager:

    def __init__(
        self,
        cfg,
        custom_tfm_train=None,
        custom_tfm_test=None,
        dataset_wrapper=None
    ):
        # Load dataset
        dataset = build_dataset(cfg)

        # Build transform
        if custom_tfm_train is None:
            tfm_train = build_transform(cfg, is_train=True)
        else:
            print("* Using custom transform for training")
            tfm_train = custom_tfm_train

        if custom_tfm_test is None:
            tfm_test = build_transform(cfg, is_train=False)
        else:
            print("* Using custom transform for testing")
            tfm_test = custom_tfm_test

        # Build train_loader_x
        train_loader_x = build_data_loader(
            cfg,
            sampler_type=cfg.DATALOADER.TRAIN_X.SAMPLER,
            data_source=dataset.train_x,
            batch_size=cfg.DATALOADER.TRAIN_X.BATCH_SIZE,
            n_domain=cfg.DATALOADER.TRAIN_X.N_DOMAIN,
            n_ins=cfg.DATALOADER.TRAIN_X.N_INS,
            tfm=tfm_train,
            is_train=True,
            dataset_wrapper=dataset_wrapper
        )

        # Build train_loader_u
        train_loader_u = None
        if dataset.train_u:
            sampler_type_ = cfg.DATALOADER.TRAIN_U.SAMPLER
            batch_size_ = cfg.DATALOADER.TRAIN_U.BATCH_SIZE
            n_domain_ = cfg.DATALOADER.TRAIN_U.N_DOMAIN
            n_ins_ = cfg.DATALOADER.TRAIN_U.N_INS

            if cfg.DATALOADER.TRAIN_U.SAME_AS_X:
                sampler_type_ = cfg.DATALOADER.TRAIN_X.SAMPLER
                batch_size_ = cfg.DATALOADER.TRAIN_X.BATCH_SIZE
                n_domain_ = cfg.DATALOADER.TRAIN_X.N_DOMAIN
                n_ins_ = cfg.DATALOADER.TRAIN_X.N_INS

            train_loader_u = build_data_loader(
                cfg,
                sampler_type=sampler_type_,
                data_source=dataset.train_u,
                batch_size=batch_size_,
                n_domain=n_domain_,
                n_ins=n_ins_,
                tfm=tfm_train,
                is_train=True,
                dataset_wrapper=dataset_wrapper
            )

        # Build val_loader
        val_loader = None
        if dataset.val:
            val_loader = build_data_loader(
                cfg,
                sampler_type=cfg.DATALOADER.TEST.SAMPLER,
                data_source=dataset.val,
                batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
                tfm=tfm_test,
                is_train=False,
                dataset_wrapper=dataset_wrapper
            )

        # Build test_loader
        test_loader = build_data_loader(
            cfg,
            sampler_type=cfg.DATALOADER.TEST.SAMPLER,
            data_source=dataset.test,
            batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
            tfm=tfm_test,
            is_train=False,
            dataset_wrapper=dataset_wrapper
        )

        # Attributes
        self._num_classes = dataset.num_classes
        self._num_source_domains = len(cfg.DATASET.SOURCE_DOMAINS)
        self._lab2cname = dataset.lab2cname

        # Dataset and data-loaders
        self.dataset = dataset
        self.train_loader_x = train_loader_x
        self.train_loader_u = train_loader_u
        self.val_loader = val_loader
        self.test_loader = test_loader

        if cfg.VERBOSE:
            self.show_dataset_summary(cfg)

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def num_source_domains(self):
        return self._num_source_domains

    @property
    def lab2cname(self):
        return self._lab2cname

    def show_dataset_summary(self, cfg):
        dataset_name = cfg.DATASET.NAME
        source_domains = cfg.DATASET.SOURCE_DOMAINS
        target_domains = cfg.DATASET.TARGET_DOMAINS

        table = []
        table.append(["Dataset", dataset_name])
        if source_domains:
            table.append(["Source", source_domains])
        if target_domains:
            table.append(["Target", target_domains])
        table.append(["# classes", f"{self.num_classes:,}"])
        table.append(["# train_x", f"{len(self.dataset.train_x):,}"])
        if self.dataset.train_u:
            table.append(["# train_u", f"{len(self.dataset.train_u):,}"])
        if self.dataset.val:
            table.append(["# val", f"{len(self.dataset.val):,}"])
        table.append(["# test", f"{len(self.dataset.test):,}"])

        print(tabulate(table))


class DatasetWrapper(TorchDataset):
    def __init__(self, cfg, data_source, transform=None, is_train=False):
        # ... (保留你原有的 self.cfg = cfg 到 self.return_img0 = cfg.DATALOADER.RETURN_IMG0)
        self.cfg = cfg
        self.data_source = data_source
        self.transform = transform 
        self.is_train = is_train
        self.k_tfm = cfg.DATALOADER.K_TRANSFORMS if is_train else 1
        self.return_img0 = cfg.DATALOADER.RETURN_IMG0

        # === 【新增】：定义绝对确定性的 Mask Transform ===
        interp_mode = INTERPOLATION_MODES[cfg.INPUT.INTERPOLATION]
        self.mask_transform = T.Compose([
            T.Resize(cfg.INPUT.SIZE, interpolation=interp_mode),
            T.ToTensor()
        ])

        # add noise
        if cfg.DATASET.NOISE_LABEL == True:
            self.num_classes = cfg.DATASET.num_class
            self.noise_label = []
            self.gt_noise_label = []
            self.r = cfg.DATASET.NOISE_RATE
            if self.is_train == True:
                self.train_data = []
                self.train_label = []
                for item in data_source:
                    temp_img = Image.open(item.impath)
                    temp_array = np.array(temp_img)
                    temp_img.close()
                    self.train_data.append(temp_array)
                    self.train_label.append(item.label)
                idx = list(range(len(data_source)))
                random.shuffle(idx)
                num_noise = int(self.r*len(data_source))
                if(num_noise > 0):
                    print("add noise ")
                noise_idx = idx[:num_noise]
                for i in range(len(data_source)):
                    if i in noise_idx:
                        if self.cfg.DATASET.NOISE_TYPE == 'sym':
                            noiselabel = random.randint(0, self.num_classes-1)
                            while noiselabel == self.data_source[i].label:
                                noiselabel = random.randint(0, self.num_classes-1)
                            self.noise_label.append(noiselabel)
                            self.data_source[i].label = noiselabel
                            self.data_source[i].target = noiselabel                                   
                        elif self.cfg.DATASET.NOISE_TYPE == 'asym':
                            if self.data_source[i].label < self.num_classes-1:
                                noiselabel = self.data_source[i].label + 1
                            else:
                                noiselabel = 0
                            self.noise_label.append(noiselabel)
                            self.data_source[i].label = noiselabel
                            self.data_source[i].target = noiselabel
                    else:
                        self.noise_label.append(self.train_label[i])
                    self.gt_noise_label.append(self.train_label[i])
                    self.data_source[i].gttarget = self.train_label[i]
            elif self.is_train == False:
                self.test_data = []
                self.test_label = []
                for item in data_source:
                    temp_img = Image.open(item.impath)
                    temp_array = np.array(temp_img)
                    temp_img.close()
                    self.test_data.append(temp_array)
                    self.test_label.append(item.label)

        if self.k_tfm > 1 and transform is None:
            raise ValueError(
                "Cannot augment the image {} times "
                "because transform is None".format(self.k_tfm)
            )

        # Build transform that doesn't apply any data augmentation
        interp_mode = INTERPOLATION_MODES[cfg.INPUT.INTERPOLATION]
        to_tensor = []
        to_tensor += [T.Resize(cfg.INPUT.SIZE, interpolation=interp_mode)]
        to_tensor += [T.ToTensor()]
        if "normalize" in cfg.INPUT.TRANSFORMS:
            normalize = T.Normalize(
                mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD
            )
            to_tensor += [normalize]
        self.to_tensor = T.Compose(to_tensor)

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        item = self.data_source[idx]

        # 考虑到 getattr 避免你在 is_train=False 时未生成 target 导致报错
        output = {
            "label": item.label,
            "domain": item.domain,
            "target": getattr(item, 'target', item.label), 
            "gttarget": getattr(item, 'gttarget', item.label),
            "impath": item.impath,
            "index": idx
        }

        # 1. 读取原始图像 [H, W, 3]
        img0 = read_image(item.impath)

        # 2. 读取物理掩码 Mask_cfar [H, W]
        import os
        from PIL import Image
        mask_path = item.impath.replace("mstar-224", "CFARMASK4")
        base_name, _ = os.path.splitext(mask_path)
        mask_path = base_name + ".png"

        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"[NLPrompt 致命错误] 未找到对应的 CFAR 掩码文件: {mask_path}")
        mask0 = Image.open(mask_path).convert("L") # 单通道读取

        # 3. 施加数据变换 (当前 transform 中空间随机性已被全部抹除)
        if self.transform is not None:
            if isinstance(self.transform, (list, tuple)):
                for i, tfm in enumerate(self.transform):
                    img = self._transform_image(tfm, img0)
                    keyname = "img" if i == 0 else f"img{i + 1}"
                    output[keyname] = img # DataLoader 聚合后为: [B, 3, 224, 224]
            else:
                output["img"] = self._transform_image(self.transform, img0) # [B, 3, 224, 224]
        else:
            output["img"] = img0

        # 4. 施加掩码变换并打包入字典
        output["mask"] = self.mask_transform(mask0) # DataLoader 聚合后为: [B, 1, 224, 224]

        if self.return_img0:
            output["img0"] = self.to_tensor(img0)  

        return output

    def _transform_image(self, tfm, img0):
        img_list = []

        for k in range(self.k_tfm):
            img_list.append(tfm(img0))

        img = img_list
        if len(img) == 1:
            img = img[0]

        return img
