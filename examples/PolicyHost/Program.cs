// Test harness. Request rows carry float32 observations followed by optional
// per-choice mask bytes. Replies carry controls or one integer per branch.
using System;
using System.IO;
using PlayAgents;

static class Program
{
    static int Main(string[] args)
    {
        try
        {
            var actor = new PortableActor(File.ReadAllBytes(args[0]));
            var x = new float[actor.Features];
            var controls = new float[actor.Actions];
            var choices = new int[actor.BranchCount];
            var mask = new bool[actor.MaskLength];
            using (var input = new BinaryReader(new BufferedStream(Console.OpenStandardInput())))
            using (var output = new BinaryWriter(new BufferedStream(Console.OpenStandardOutput())))
            {
                while (true)
                {
                    int count = input.ReadInt32();
                    if (count == 0) break;
                    if (count < 0) throw new InvalidDataException("Invalid row count");
                    for (int i = 0; i < count; i++)
                    {
                        for (int k = 0; k < x.Length; k++) x[k] = input.ReadSingle();
                        if (actor.Continuous)
                        {
                            actor.Predict(x, controls);
                            foreach (var control in controls) output.Write(control);
                        }
                        else
                        {
                            for (int k = 0; k < mask.Length; k++) mask[k] = input.ReadBoolean();
                            actor.DecideDiscrete(x, choices, mask);
                            foreach (var choice in choices) output.Write(choice);
                        }
                    }
                    output.Flush();
                }
            }
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine(ex.Message);
            return 2;
        }
    }
}
