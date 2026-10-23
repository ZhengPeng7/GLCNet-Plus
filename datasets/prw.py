import os.path as osp
import re

import numpy as np
from scipy.io import loadmat

from .base import BaseDataset
from configs import config


class PRW(BaseDataset):
    def __init__(self, root, transforms, split):
        self.name = "PRW"
        self.img_prefix = osp.join(root, "frames")
        super(PRW, self).__init__(root, transforms, split)

    def _get_cam_id(self, img_name):
        match = re.search(r"c\d+", img_name).group().replace("c", "")
        return int(match)

    def _load_queries(self):
        query_info = osp.join(self.root, "query_info.txt")
        with open(query_info, "rb") as f:
            raw = f.readlines()

        queries = []
        for line in raw:
            linelist = str(line, "utf-8").split(" ")
            pid = int(linelist[0])
            x, y, w, h = (
                float(linelist[1]),
                float(linelist[2]),
                float(linelist[3]),
                float(linelist[4]),
            )
            roi = np.array([x, y, x + w, y + h]).astype(np.int32)
            roi = np.clip(roi, 0, None)  # several coordinates are negative
            img_name = linelist[5][:-2] + ".jpg"
            queries.append(
                {
                    "img_name": img_name,
                    "img_path": osp.join(self.img_prefix, img_name),
                    "boxes": roi[np.newaxis, :],
                    "pids": np.array([pid]),
                    "cam_id": self._get_cam_id(img_name),
                }
            )
        return queries

    def _load_split_img_names(self):
        """
        Load the image names for the specific split.
        """
        assert self.split in ("train", "gallery")
        if self.split == "train":
            imgs = loadmat(osp.join(self.root, "frame_train.mat"))["img_index_train"]
        else:
            imgs = loadmat(osp.join(self.root, "frame_test.mat"))["img_index_test"]
        return [img[0][0] + ".jpg" for img in imgs]

    def _load_annotations(self):
        if self.split == "query":
            return self._load_queries()

        annotations = []
        imgs = self._load_split_img_names()
        for img_name in imgs:
            anno_path = osp.join(self.root, "annotations", img_name)
            anno = loadmat(anno_path)
            box_key = "box_new"
            if box_key not in anno.keys():
                box_key = "anno_file"
            if box_key not in anno.keys():
                box_key = "anno_previous"
            assert box_key in anno, f"PRW annotation {anno_path} has none of box_new/anno_file/anno_previous"

            rois = anno[box_key][:, 1:]
            ids = anno[box_key][:, 0]

            # Convert xywh -> xyxy first, then clip: clipping x/y before the conversion would
            # shift the far edge by the clipped amount instead of cropping the box (query path
            # in _load_queries already converts first).
            rois[:, 2:] += rois[:, :2]
            rois = np.clip(rois, 0, None)
            ids[ids == -2] = config.unlabeled_pid  # unlabeled people
            annotations.append(
                {
                    "img_name": img_name,
                    "img_path": osp.join(self.img_prefix, img_name),
                    "boxes": rois.astype(np.int32),
                    "pids": ids.astype(np.int32),
                    "cam_id": self._get_cam_id(img_name),
                }
            )

        if self.split == "train":
            # Dense remap of the raw labeled ids {1..478, 480..483, 932} (483 identities; 479 is
            # query-side only) to contiguous 1..483 so every labeled identity fits the OIM LUT.
            # Raw ids 483/932 would overflow lut_size and be trained against rotating CQ slots;
            # missing 479 would leave a permanently-zero LUT row. Gallery/query keep raw ids —
            # evaluation matches query pid against gallery pid and never touches the LUT.
            labeled = sorted({int(p) for anno in annotations for p in anno["pids"] if p != config.unlabeled_pid})
            pid_map = {raw: new for new, raw in enumerate(labeled, start=1)}
            pid_map[config.unlabeled_pid] = config.unlabeled_pid
            for anno in annotations:
                anno["pids"] = np.array([pid_map[int(p)] for p in anno["pids"]], dtype=np.int32)
        return annotations
