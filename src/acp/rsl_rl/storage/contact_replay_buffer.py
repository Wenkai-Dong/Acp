# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
import torch
import warnings
from dataclasses import dataclass
from tensordict import TensorDict

import isaaclab.utils.math as math_utils

class ContactReplayBuffer:

    class Recorder:

        def __init__(
            self,
            obs: TensorDict,
            obs_groups: list,
            obs_groups_2d: list,
            num_envs: int,
            max_episode_length: int,
            device: str = "cpu",
        ) -> None:
            """Initialize an empty recorder container."""
            self.num_envs = num_envs
            self.max_episode_length = max_episode_length
            self.device = device
            self.obs_groups = obs_groups
            self.obs_groups_2d = obs_groups_2d
            self.env_ids = torch.arange(num_envs, device=device)

            self.lengths = torch.zeros(num_envs, dtype=torch.long, device=device)
            self.motion_types = torch.zeros(num_envs, dtype=torch.long, device=device)
            self.motion_clips = torch.zeros(num_envs, dtype=torch.long, device=device)

            self.observations = TensorDict(
                {
                    obs_group: torch.zeros(max_episode_length, *obs[obs_group].shape, dtype=obs[obs_group].dtype, device=device)
                    for obs_group in obs_groups
                },
                batch_size=[max_episode_length, num_envs],
                device=self.device,
            )
            for obs_group in obs_groups_2d:
                self.observations[obs_group] = torch.zeros(
                    max_episode_length, obs[obs_group].shape[0], 1, *obs[obs_group].shape[2:], dtype=obs[obs_group].dtype, device=device
                )

            self.clip_progress = torch.zeros(
                2, *obs["hindsight_contact_labeling"]["clip_progress"].shape, device=self.device
            )

            self.contact_force_z = torch.zeros(
                max_episode_length, *obs["hindsight_contact_labeling"]["contact_force_z"].shape, device=self.device
            )

            self.contact_pos_w = torch.zeros(
                max_episode_length, *obs["hindsight_contact_labeling"]["contact_pos_w"].shape, device=self.device
            )

            self.sensor_pose_w = torch.zeros(
                max_episode_length, *obs["hindsight_contact_labeling"]["sensor_pose_w"].shape, device=self.device
            )

        def reset(self, env_ids) -> None:
            self.lengths[env_ids] = 0

        def add_obs(self, obs: TensorDict, motion_reference) -> None:
            new_ids = (self.lengths == 0).nonzero(as_tuple=False).squeeze(-1)
            if len(new_ids) > 0:
                types, clips = motion_reference.get_current_motion_type_clip(new_ids)
                self.motion_types[new_ids] = types.to(self.device)
                self.motion_clips[new_ids] = clips.to(self.device)
                self.clip_progress[0, new_ids] = obs["hindsight_contact_labeling"]["clip_progress"][new_ids]

            self.clip_progress[1] = obs["hindsight_contact_labeling"]["clip_progress"]

            # Core
            valid_ids = (self.lengths < self.max_episode_length).nonzero(as_tuple=False).squeeze(-1)
            if len(valid_ids) > 0:
                steps = self.lengths[valid_ids]
                for obs_group in self.obs_groups:
                    self.observations[obs_group][steps, valid_ids] = obs[obs_group][valid_ids]
                for obs_group in self.obs_groups_2d:
                    self.observations[obs_group][steps, valid_ids] = obs[obs_group][valid_ids, 2:3]
                self.contact_force_z[steps, valid_ids] = obs["hindsight_contact_labeling"]["contact_force_z"][valid_ids]
                self.contact_pos_w[steps, valid_ids] = obs["hindsight_contact_labeling"]["contact_pos_w"][valid_ids]
                self.sensor_pose_w[steps, valid_ids] = obs["hindsight_contact_labeling"]["sensor_pose_w"][valid_ids]
                # Increment the counter
                self.lengths[valid_ids] += 1


    @dataclass
    class Batch:

        observations: TensorDict

        link_contact_pos: torch.Tensor

        link_contact_flags: torch.Tensor

    def __init__(
        self,
        motion_type_to_clips: dict[str, list[int]],
        capacity: int,
        max_memory_fraction: float | None,
        minimum_replay_entries_before_updating: int,
        vertical_contact_force_threshold: float,
        minimum_contact_segment_duration: int,
        contact_lookahead_horizon: int,
        target_footprint_in_body_yaw_coordinates: list[list[float]],
        device: str = "cpu",
    ) -> None:
        # Hindsight labeling parameters
        self.vertical_contact_force_threshold = vertical_contact_force_threshold
        self.minimum_contact_segment_duration = minimum_contact_segment_duration
        self.contact_lookahead_horizon = contact_lookahead_horizon
        self.target_footprint_in_body_yaw_coordinates = target_footprint_in_body_yaw_coordinates

        # Replay parameters
        self.motion_type_to_clips = motion_type_to_clips
        self.num_types = len(motion_type_to_clips)
        self.num_clips = sum(len(clips) for clips in motion_type_to_clips.values())
        self.num_slots = capacity // self.num_clips
        self.min_slots_per_clip = math.ceil(minimum_replay_entries_before_updating / self.num_clips)
        self.max_memory_fraction = max_memory_fraction
        self.device = device

        self.clip_to_type = torch.zeros(self.num_clips, dtype=torch.long, device=device)
        for type_id, clips in enumerate(motion_type_to_clips.values()):
            self.clip_to_type[clips] = type_id

        # Initialize the write cursor and storage fields
        self.cursor = torch.zeros(self.num_clips, dtype=torch.long, device=device)
        self.count = torch.zeros(self.num_clips, dtype=torch.long, device=device)
        self.observations: TensorDict | None = None
        self.link_contact_pos: torch.Tensor | None = None
        self.link_contact_flags: torch.Tensor | None = None

    @property
    def size(self) -> int:
        """Return the number of stored transitions across all environments."""
        return int(self.count.sum().item())

    def _initialize_storage(self, recorder: ContactReplayBuffer.Recorder) -> None:
        # Limit capacity to the configured fraction of free GPU memory
        if self.max_memory_fraction is not None and torch.device(self.device).type == "cuda":
            free_memory, _ = torch.cuda.mem_get_info(torch.device(self.device))
            bytes_per_step = sum(
                value[0, 0].numel() * value.element_size()  # type: ignore
                for value in (
                    *recorder.observations.values(include_nested=True, leaves_only=True),
                    recorder.contact_force_z,
                    recorder.contact_pos_w,
                )
            )
            bytes_per_slot = bytes_per_step * self.num_clips
            num_affordable_steps = int(self.max_memory_fraction * free_memory) // bytes_per_slot
            if num_affordable_steps < self.num_slots:
                warnings.warn(
                    f"Reducing replay from {self.num_slots} to {num_affordable_steps} steps per environment"
                    " to fit the configured GPU memory fraction.",
                )
                self.num_slots = num_affordable_steps

        # Ensure the minimum replay window still fits
        if self.num_slots < self.min_slots_per_clip:
            raise ValueError(f"Replay capacity must hold at least {self.min_slots_per_clip} steps per environment.")

        # Allocate mutable tensors even when collection runs under inference mode
        with torch.inference_mode(False):
            self.observations = TensorDict(
                {
                    key: torch.empty(self.num_clips, self.num_slots, *value.shape[2:], dtype=value.dtype, device=self.device)
                    for key, value in recorder.observations.items(include_nested=True, leaves_only=True)
                },
                batch_size=[self.num_clips, self.num_slots],
                device=self.device,
            )
            self.link_contact_flags = torch.empty(
                self.num_clips, self.num_slots, *recorder.contact_force_z.shape[2:], dtype=recorder.contact_force_z.dtype, device=self.device
            )
            self.link_contact_pos  = torch.empty(
                self.num_clips, self.num_slots, *recorder.contact_pos_w.shape[2:], dtype=recorder.contact_pos_w.dtype, device=self.device
            )

    @torch.no_grad()
    def add_recorder(self, recorder: ContactReplayBuffer.Recorder, time_outs: torch.Tensor) -> None:
        # Initialize storage
        if self.observations is None:
            self._initialize_storage(recorder)

        self.write_recorder(recorder, time_outs)

    @torch.no_grad()
    def write_recorder(self, recorder: ContactReplayBuffer.Recorder, time_outs: torch.Tensor) -> None:
        time_outs_ids = time_outs.nonzero(as_tuple=False).squeeze(-1)
        if len(time_outs_ids) == 0:
            return

        progress_start = recorder.clip_progress.squeeze(-1)[0, time_outs_ids]
        progress_end = recorder.clip_progress.squeeze(-1)[1, time_outs_ids]
        success_ids = time_outs_ids[(progress_start <= 0.1) & (progress_end >= 0.9)]
        if len(success_ids) == 0:
            return

        for env_id in success_ids.tolist():
            link_contact_pos, link_contact_flags = self._label_episode(recorder, env_id)
            n = link_contact_pos.shape[0]
            clip = int(recorder.motion_clips[env_id])

            slots = (self.cursor[clip] + torch.arange(n, device=self.device)) % self.num_slots

            self.observations[clip, slots] = recorder.observations[:n, env_id]
            self.link_contact_pos[clip, slots] = link_contact_pos
            self.link_contact_flags[clip, slots] = link_contact_flags.float()   # 注意 .float()

            # 更新写指针和数量
            self.cursor[clip] = (self.cursor[clip] + n) % self.num_slots
            self.count[clip] = (self.count[clip] + n).clamp(max=self.num_slots)

    def _label_episode(self, recorder: ContactReplayBuffer.Recorder, env_id):
        lengths = int(recorder.lengths[env_id])
        contact_force_z = recorder.contact_force_z[:lengths, env_id]    # (lengths, 9)
        contact_pos_w = recorder.contact_pos_w[:lengths, env_id]
        sensor_pose_w = recorder.sensor_pose_w[:lengths, env_id]

        num_links = contact_force_z.shape[1]

        contact = contact_force_z.abs() > self.vertical_contact_force_threshold   # (lengths, 9)

        for link in range(num_links):
            link_contact = contact[:, link]

            # 补上很短的空洞
            values, counts = torch.unique_consecutive(link_contact, return_counts=True)
            is_gap = ~values & (counts <= 2)  # 短的"没接触"段
            is_gap[0] = False  # 开头那段不是两段接触之间的空洞
            is_gap[-1] = False  # 结尾那段也不是
            link_contact = torch.repeat_interleave(values | is_gap, counts)

            # 去掉很短的接触段
            values, counts = torch.unique_consecutive(link_contact, return_counts=True)
            link_contact = torch.repeat_interleave(values & (counts >= self.minimum_contact_segment_duration), counts)

            contact[:, link] = link_contact

        # 2.1 接触开始的帧：这一帧接触，上一帧没接触
        onset = torch.zeros_like(contact)
        onset[1:] = contact[1:] & ~contact[:-1]

        # 2.2 每一帧之后（不含这一帧）最近的接触开始帧
        BIG = lengths + 1
        t_idx = torch.arange(lengths, device=contact.device).unsqueeze(-1).expand(lengths, num_links)  # [n, 9]
        onset_idx = torch.where(onset, t_idx, torch.full_like(t_idx, BIG))
        suffix_min = torch.flip(torch.cummin(torch.flip(onset_idx, [0]), dim=0).values, [0])  # 第 t 帧及以后最近的
        next_frame = torch.full_like(onset_idx, BIG)
        next_frame[:-1] = suffix_min[1:]  # 严格在 t 之后

        # 2.3 只要 75 步以内的
        link_contact_flags = (next_frame < BIG) & (next_frame - t_idx <= self.contact_lookahead_horizon)  # [n, 9]

        # 2.4 取出那一帧的接触位置（世界坐标）
        safe_frame = torch.where(link_contact_flags, next_frame, torch.zeros_like(next_frame))  # BIG 会越界，先换成 0
        link_idx = torch.arange(num_links, device=contact.device).expand(lengths, num_links)
        next_pos_w = contact_pos_w[safe_frame, link_idx]  # [n, 9, 3]

        # 2.5 保险：取到的位置如果是 nan，就不算
        link_contact_flags = link_contact_flags & ~torch.isnan(next_pos_w).any(-1)

        # 3. 转到第 t 步的 pelvis 坐标系（和 _update_command_by_env_ids 一样，只转 yaw）
        root_pos_w = sensor_pose_w[:, :3]  # [n, 3]
        root_quat_w = sensor_pose_w[:, 3:7]  # [n, 4]
        root_rel_w = next_pos_w - root_pos_w[:, None, :]  # [n, 9, 3]
        yaw_q = math_utils.yaw_quat(root_quat_w)[:, None, :].expand(-1, num_links, -1)  # [n, 9, 4]
        link_contact_pos = math_utils.quat_apply_inverse(yaw_q, root_rel_w)  # [n, 9, 3]

        # 4. 范围过滤：只要落在 planner 高度图范围内的（和 in_sensor 一样）
        in_footprint = (
            (link_contact_pos[..., 0] >= self.target_footprint_in_body_yaw_coordinates[0][0])
            & (link_contact_pos[..., 0] <= self.target_footprint_in_body_yaw_coordinates[0][1])
            & (link_contact_pos[..., 1] >= self.target_footprint_in_body_yaw_coordinates[1][0])
            & (link_contact_pos[..., 1] <= self.target_footprint_in_body_yaw_coordinates[1][1])
        )
        link_contact_flags = link_contact_flags & in_footprint

        # 没有目标的地方，位置清零（和第一阶段的 nan_to_num(..., nan=0.0) 一样）
        link_contact_pos = torch.where(
            link_contact_flags.unsqueeze(-1), link_contact_pos, torch.zeros_like(link_contact_pos)
        )

        return link_contact_pos, link_contact_flags

    def sample(self, batch_size: int) -> ContactReplayBuffer.Batch:
        valid_clip = self.count > 0  # (num_clips,)
        valid_clips_per_type = torch.zeros(self.num_types, dtype=torch.float, device=self.device)
        valid_clips_per_type.index_add_(0, self.clip_to_type, valid_clip.float())

        clip_weights = torch.where(
            valid_clip,
            1.0 / valid_clips_per_type[self.clip_to_type].clamp(min=1.0),
            0.0,
        )
        clips = torch.multinomial(clip_weights, batch_size, replacement=True)  # (batch_size,)

        counts = self.count[clips]  # (batch_size,) 每个被抽中的 clip 各自存了多少步
        slots = (torch.rand(batch_size, device=self.device) * counts).long().clamp(max=counts - 1)

        return ContactReplayBuffer.Batch(
            observations=self.observations[clips, slots],  # type: ignore
            link_contact_pos=self.link_contact_pos[clips, slots],  # type: ignore
            link_contact_flags=self.link_contact_flags[clips, slots],  # type: ignore
        )
