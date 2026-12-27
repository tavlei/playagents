using System;
using System.IO;
using PlayAgents;

// One request per batch. Stdout is reserved for little-endian float32 replies.
int count = int.Parse(args[0]);
var random = new Random(int.Parse(args[1]));
var paddle = new int[count];
var spark = new int[count];
var state = new float[3];
var actions = new byte[count];
int tick = 0;
bool ready = false;
using var input = Console.OpenStandardInput();
using var output = new BinaryWriter(new BufferedStream(Console.OpenStandardOutput()));

void ResetLane(int i)
{
    paddle[i] = random.Next(CatchRules.Width);
    spark[i] = random.Next(CatchRules.Width);
}

while (true)
{
    int command = input.ReadByte();
    if (command == -1) break;
    if (command == 'R')
    {
        tick = 0;
        for (int i = 0; i < count; i++) ResetLane(i);
        ready = true;
    }
    else if (command == 'E' && count == CatchRules.Width * CatchRules.Width)
    {
        tick = 0;
        for (int i = 0; i < count; i++)
        {
            paddle[i] = i / CatchRules.Width;
            spark[i] = i % CatchRules.Width;
        }
        ready = true;
    }
    else if (command == 'S' && ready)
    {
        input.ReadExactly(actions);
        tick++;
    }
    else throw new InvalidDataException("Expected reset or step after reset");

    bool terminal = tick == CatchRules.Horizon;
    if (terminal) tick = 0;
    for (int i = 0; i < count; i++)
    {
        float reward = 0;
        if (command == 'S') paddle[i] = CatchRules.Move(paddle[i], actions[i]);
        if (terminal)
        {
            reward = CatchRules.Caught(paddle[i], spark[i]) ? 1 : -1;
            ResetLane(i);
        }
        CatchRules.Observe(paddle[i], spark[i], tick, state);
        foreach (float feature in state) output.Write(feature);
        output.Write(reward);
    }
    output.Flush();
}
