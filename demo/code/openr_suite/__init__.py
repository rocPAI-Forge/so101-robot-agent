"""SO-101 horizontal pin insertion through the shared Direct gripper tools."""
from __future__ import annotations

from typing import Any

from uni_robot_agent.integrations.gripper import (
    CLEAN_TOOLS, DIRECT_TOOLS, GripperOptions, add_gripper_cli_args,
    build_gripper_spec, create_session, validate_gripper_cli,
)


def add_cli_args(parser):
    add_gripper_cli_args(parser)


def validate_cli(args: Any) -> None:
    validate_gripper_cli(args)
    if args.action_model_url:
        raise ValueError("SO-101 Direct integration does not use an action-model server")
    if args.sam3_url:
        raise ValueError("SO-101 RGB-only profile requires --no-sam3")


def get_integration_spec():
    from uni_robot_agent.context.prompt import Prompt, register_prompt_builder

    @register_prompt_builder("so101")
    def prompt(context):
        episode = context.episode
        result = Prompt(user=context.task or (episode.instruction if episode else ""), system=(
            "Use the registered SO-101 robot tools. Positions are world metres and internal "
            "quaternions are wxyz at the registered grasp site. Submitting finish does not "
            "determine task success; success is verified from the robot's final state."
        ))
        if episode:
            result = result.append(system="Environment description:\n" + episode.description.environment.model_dump_json())
            if context.tool_profile != "clean":
                result = result.append(user="Initial measured state:\n" + episode.state.model_dump_json())
        return result

    return build_gripper_spec(
        name="so101", create_session=create_session,
        tool_profiles={"clean": CLEAN_TOOLS, "direct": DIRECT_TOOLS},
        add_cli_args=add_cli_args, validate_cli=validate_cli,
        config_model=GripperOptions)
