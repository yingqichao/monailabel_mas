# Copyright (c) 2024-2025 NVIDIA CORPORATION.  All rights reserved.

"""Converts unlabeled session data into the ClipGT format."""

import json
import os
import pathlib
import re
import shutil
from typing import Collection, Dict, List, Optional, Tuple, Union
import uuid
import logging
import pandas as pd

from auto.data.clip import gt_4_clip_components, writer

RIG_PRIORITY_REGEX = (
    "rig_lidar_camera_aligned.json",
    "rig_dynamic_calibration.json",
    "rig_in_car.*.json",
    "rig_nominal.json",
)

logger = logging.getLogger(__name__)

def _first_matching_regex(string: str, patterns: Collection[str]) -> int:
    """
    Get the index of the first matching regex from a list of patterns.

    Args:
        string: The string to match patterns against.
        patterns: A list of patterns. These will be matched against string and the index of the
        first matching pattern will be returned.

    Returns:
        The first index in `patterns` such that `string` matches the element of `patterns` at that
        index. Or the length of patterns if no match is found.
    """
    for index, pattern in enumerate(patterns):
        if re.match(pattern=pattern, string=string) is not None:
            return index
    return len(patterns)


def sessions_to_clips(
    sessions_dir: pathlib.Path,
    output_dir: pathlib.Path,
    clip_ids: Dict[str, Optional[str]] = {},
    padding: int = 0,
    mapping_name: str = "sessions_to_clips.csv",
    per_session_mapping_name: Optional[str] = "session_to_clip.csv",
) -> None:
    """Converts multiple unlabeled session data dirs into the ClipGT format.

    The resulting mapping file is named sessions_to_clips.csv. In order for all the required
    files to be available the session should be mounted/downloaded with the following flags:

    maglev av sessions download 0fa61b42-7282-11ec-84a5-00044bf655de \
    --output /home/ppiper/unlabeled/session \
    --include-timestamps \
    --include-seek \
    --passthrough-patterns \
    '*derived/dgps*,*/orig_rr_cmd_params.txt,*/aux_info,*/config/*.json,*/*-virtual.json,*/rig_*,\
    */software_versions.json,*/**/run_info*'

    Args:
        sessions_dir: Directory containing the mounted/downloaded sessions.
        output_dir: Directory to write the unlabeled clips and session id to clip id mapping parquet
            to.
        clip_ids: Mapping of session dir name to clip id. If the session dir name is missing or the
            value is None, a new clip id will be created. For example:
                {
                    "{session-0-uuid}_{start}_{end}": "{clip-a-uuid}",
                    "{session-1-uuid}_{start}_{end}": None,
                }
        padding: Number of seconds to start the clip after the session start. Used if the sensors
            need some ramp up time for good predictions and a padding was added to the
            mount/download.
        per_session_mapping_name: If provided, a per session to clip (one line) mapping will be
            created under output_dir/<clip_id>

    Raise:
        ValueError if the session dirs are not in the format
        <session_uuid>_<start_micros>_<end_micros>.
    """
    sessions_to_clips_data: Dict[str, List] = {
        "session_uuid": [],
        "start_micros": [],
        "end_micros": [],
        "clip_id": [],
    }

    for entry in sorted(os.listdir(sessions_dir)):
        try:
            entry_path = sessions_dir / entry
            if entry_path.is_dir():
                session_dir_name_components = entry.split("_")
                if len(session_dir_name_components) != 3:
                    raise ValueError(
                        "Session dirs expected to be in the format "
                        "<session_uuid>_<start_micros>_<end_micros>"
                    )
                session_id = session_dir_name_components[0]
                # This could possibly be the same as the original start or have padding baked in, but
                # this value is only needed to identify the session chop dir.
                start_micros = int(session_dir_name_components[1])
                orig_start_micros = start_micros + (padding * 1_000_000)
                end_micros = int(session_dir_name_components[2])
                clip_id = session_to_clip(
                    session_dir=entry_path,
                    output_dir=output_dir,
                    clip_id=clip_ids.get(entry, None),
                    start_micros=orig_start_micros,
                    end_micros=end_micros,
                )
                sessions_to_clips_data["session_uuid"].append(session_id)
                sessions_to_clips_data["start_micros"].append(orig_start_micros)
                sessions_to_clips_data["end_micros"].append(end_micros)
                sessions_to_clips_data["clip_id"].append(str(clip_id))

                if per_session_mapping_name:
                    # The current session is the latest one added to the overall mapping.
                    df = pd.DataFrame(
                        data={
                            "session_uuid": [session_id],
                            "start_micros": [orig_start_micros],
                            "end_micros": [end_micros],
                            "clip_id": [str(clip_id)],
                        }
                    )
                    os.makedirs(output_dir / str(clip_id), exist_ok=True)
                    df.to_csv(
                        output_dir / str(clip_id) / per_session_mapping_name, index=False
                    )
        except ValueError as e:
            logger.warning(f"We are skipping {entry} due to error: {e}")

    df = pd.DataFrame(data=sessions_to_clips_data)
    df.to_csv(output_dir / mapping_name, index=False)


def session_to_clip(
    session_dir: pathlib.Path,
    output_dir: pathlib.Path,
    clip_id: Optional[Union[str, uuid.UUID]] = None,
    start_micros: Optional[int] = None,
    end_micros: Optional[int] = None,
) -> uuid.UUID:
    """Converts unlabeled session data into the ClipGT format.

    In order for all the required files to be available the session should be mounted/downloaded
    with the following flags:

    maglev av sessions download 0fa61b42-7282-11ec-84a5-00044bf655de \
    --output /home/ppiper/unlabeled/session \
    --include-timestamps \
    --include-seek \
    --passthrough-patterns \
    '*derived/dgps*,*/orig_rr_cmd_params.txt,*/aux_info,*/config/*.json,*/*-virtual.json,*/rig_*,\
    */software_versions.json,*/**/run_info*'

    Args:
        session_dir: Directory containing the mounted/downloaded session.
        output_dir: Directory to write the unlabeled clip to.
        clip_id: Id to use for the unlabeled clip. By default this function will try to extract the
            session id from the bottom level dir name of session_dir and use that as the clip id.
            Must be an UUID or the clip writer will fail.
        start_micros: Beginning timestamp of the session in microseconds.
        end_micros: End timestamp of the session in microseconds.

    Returns:
        The clip id associated with the new clip.

    Raise:
        ValueError if the timestamps are not provided and can't be inferred from the session dir.
        ValueError if no rig file is found in `session_dir` / `clip_id`
    """
    # Clipped sessions have the dir name of <id>_<start>_<end>
    session_dir_name_components = session_dir.name.split("_")
    session_id = session_dir_name_components[0]
    if clip_id is None:
        clip_id = uuid.uuid4()
    if start_micros is None or end_micros is None:
        if len(session_dir_name_components) != 3:
            raise ValueError(
                "Start or end micros not provided, and they cannot be inferred from the "
                "session_dir name."
            )
        start_micros = int(session_dir_name_components[1])
        end_micros = int(session_dir_name_components[2])

    unlabeled_recordings = output_dir / str(clip_id) / "recordings"
    os.makedirs(unlabeled_recordings / "avingest_rigs", exist_ok=True)
    # Much faster than `shutil.copytree(..., symlinks=True)``
    os.system(f"cp -rs {session_dir}/. {unlabeled_recordings}/")

    priority_rig_file, all_rig_files = get_rig_file(unlabeled_recordings)

    for file in all_rig_files:
        shutil.move(
            str(unlabeled_recordings / file),
            str(unlabeled_recordings / "avingest_rigs"),
        )

    with open(unlabeled_recordings / "avingest_rigs" / priority_rig_file) as f:
        rig_json = json.dumps((json.load(f)))

    writer.write(
        output_dir,
        clip_id,
        [
            gt_4_clip_components.Clip(
                key=gt_4_clip_components.ClipKey(
                    session_id=session_id,
                    clip_id=str(clip_id),
                    time_range=gt_4_clip_components.TimeRange(
                        start_micros=start_micros,
                        end_micros=end_micros,
                    ),
                ),
                ground_truth_calibration="UNLABELED",
                ground_truth_egomotion="UNLABELED",
            ),
        ],
        [
            gt_4_clip_components.CalibrationEstimate(
                key=gt_4_clip_components.CalibrationKey(
                    clip_id=str(clip_id),
                    timestamp_micros=-1,
                ),
                name="UNLABELED",
                rig_json=rig_json,
            ),
        ],
    )

    if isinstance(clip_id, str):
        clip_id = uuid.UUID(clip_id)
    return clip_id


def get_rig_file(recordings_dir: pathlib.Path) -> Tuple[str, List[str]]:
    """Find the highest priority rig file in the session directory.

    Args:
        recordings_dir: The recordings dir that holds the rig files.

    Returns:
        The highest priority and a list of all rig files.
    """

    # Capture all of the possible rig jsons e.g. rig_dynamic_calibration.json, rig_meta.json,
    # rig_dynamic_calibration_bootstrap.json, rig_nominal.json.
    all_rig_files = [
        file
        for file in os.listdir(recordings_dir)
        if file.startswith("rig") and file.endswith(".json")
    ]
    if len(all_rig_files) == 0:
        raise ValueError("Could not find any rig files in {}".format(recordings_dir))
    # Choose the one with highest priority to create the CalibrationEstimate.
    # Rigs not matching any element of RIG_PRIORITY_REGEX will be given lowest priority.
    priority_rig_file = min(
        all_rig_files,
        key=lambda x: (_first_matching_regex(string=x, patterns=RIG_PRIORITY_REGEX), x),
    )
    return priority_rig_file, all_rig_files
