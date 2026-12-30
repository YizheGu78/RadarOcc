"""Use the v2 registrations and rebuild candidates for Doppler box ranking."""
from mmdet.datasets import DATASETS

from temporal.experiments_v2.plugin import BoxZTemporalDatasetV2
from temporal.core.guidance_factory import build_guidance
from temporal.core.doppler_box import guided_pairs


@DATASETS.register_module()
class DopplerBoxDataset(BoxZTemporalDatasetV2):
    def __init__(self, doppler_guidance, **kwargs):
        if kwargs.get('box_pair_mode') != 'online':
            raise ValueError('Doppler box ranking requires online candidates, not cached one-best pairs')
        super().__init__(**kwargs)
        self.guidance = build_guidance(doppler_guidance)
        if not self.guidance or not self.guidance.ranking:
            raise ValueError('DopplerBoxDataset requires active ranking')

    def _online_box_pairs(self, example, index):
        infos = [self.data_infos[i] for i in self.sequence_indices[index]]
        if not all(info.get('ego_pose_valid', False) for info in infos):
            raise ValueError('Online box pairing requires valid ego poses')
        for slot, info in enumerate(infos[:-1]):
            if example['temporal_valid_mask'][slot] and (
                    self._order_in_scene(infos[-1])-self._order_in_scene(info) != 3-slot):
                raise ValueError('Doppler box ranking requires consecutive history')
        return guided_pairs(example, self.box_geometry, self.box_extrinsic, self.box_region_config,
                            self.box_y_gates, self.box_center_gates, self.guidance)
