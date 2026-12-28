"""Tiny ML-Agents peer for local integration tests. Runs as a separate process."""

import sys

import grpc

from playagents.unity_transport import SERVICE, VERSION, command, message_type


def run(exchange, mode):
    hello = command()
    init = hello.unity_output.rl_initialization_output
    init.communication_version = "2.0.0" if mode == "bad" else VERSION
    init.package_version = "fixture"
    config = exchange(hello)
    if mode == "bad":
        return
    assert config.unity_input.rl_initialization_input.communication_version == VERSION
    message = exchange(command())
    tick = 0
    while message.header.status == 200:
        action = message.unity_input.rl_input
        frame = command()
        out = frame.unity_output
        if action.command == 1:
            tick = 0
            assert len(action.side_channel) == 28
            brain = out.rl_initialization_output.brain_parameters.add()
            brain.brain_name = "Test"
            brain.action_spec.num_discrete_actions = 1
            brain.action_spec.discrete_branch_sizes.append(2)
        else:
            tick += 1
            choice = action.agent_actions["Test"].value[0].discrete_actions[0]
            assert choice == tick % 2
        rows = out.rl_output.agentInfos["Test"].value
        if tick and tick % 4 == 0:
            terminal = rows.add()
            terminal.id = tick // 4 - 1
            terminal.done = True
            terminal.reward = 1
        agent = rows.add()
        agent.id = tick // 4
        agent.action_mask.extend([tick % 2 == 0, tick % 2 != 0])
        obs = agent.observations.add()
        obs.shape.append(1)
        obs.float_data.data.append(tick % 4)
        message = exchange(frame)
    assert message.header.status == 400


if __name__ == "__main__":
    port = sys.argv[sys.argv.index("--mlagents-port") + 1]
    message = message_type()
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        exchange = channel.unary_unary(
            f"/{SERVICE}/Exchange",
            request_serializer=message.SerializeToString,
            response_deserializer=message.FromString,
        )
        run(exchange, sys.argv[1])
