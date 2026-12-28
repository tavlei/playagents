// SPDX-License-Identifier: Apache-2.0
// PlayAgents CPU inference. Use one instance per concurrent caller.
using System;
using System.IO;
using System.Text;

namespace PlayAgents
{
    public sealed class PortableActor
    {
        const int Hidden = 64;
        readonly int[] sizes;
        readonly float[] w1, b1, w2, b2, w3, b3;
        readonly float[] first = new float[Hidden], second = new float[Hidden];
        readonly float[] logits;

        public int Features { get; }
        public int Actions { get; }
        public bool Continuous => sizes.Length == 0;
        public int BranchCount => sizes.Length;
        public int MaskLength { get; }
        public int BranchSize(int branch) => sizes[branch];

        public PortableActor(byte[] data)
        {
            if (data == null || data.Length < 24)
                throw new InvalidDataException("Missing PlayAgents header");
            using (var reader = new BinaryReader(new MemoryStream(data, false)))
            {
                if (Encoding.ASCII.GetString(reader.ReadBytes(8)) != "PA-DENSE")
                    throw new InvalidDataException("Unknown PlayAgents policy");
                int version = reader.ReadInt32();
                Features = reader.ReadInt32();
                Actions = reader.ReadInt32();
                if (version != 1 || Features < 1 || Actions < 1)
                    throw new InvalidDataException("Invalid PlayAgents policy dimensions or version");
                int branches = reader.ReadInt32();
                long values = Hidden * ((long)Features + 1) + Hidden * (Hidden + 1L)
                            + Actions * (Hidden + 1L);
                if (branches < 0 || branches > 32 || data.LongLength != 24 + 4L * (branches + values))
                    throw new InvalidDataException("Unexpected PlayAgents file length");
                sizes = new int[branches];
                int product = 1;
                for (int i = 0; i < branches; i++)
                {
                    int count = reader.ReadInt32();
                    if (count < 1 || count > Actions / product)
                        throw new InvalidDataException("Invalid action branch");
                    product *= count;
                    MaskLength += count;
                    sizes[i] = count;
                }
                if (!Continuous && product != Actions)
                    throw new InvalidDataException("Inconsistent branch counts");
                w1 = Read(reader, Hidden * Features);
                b1 = Read(reader, Hidden);
                w2 = Read(reader, Hidden * Hidden);
                b2 = Read(reader, Hidden);
                w3 = Read(reader, Actions * Hidden);
                b3 = Read(reader, Actions);
                logits = new float[Actions];
            }
        }

        static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

        static float[] Read(BinaryReader reader, int length)
        {
            var values = new float[length];
            for (int i = 0; i < length; i++)
            {
                values[i] = reader.ReadSingle();
                if (!Finite(values[i])) throw new InvalidDataException("Non-finite weight");
            }
            return values;
        }

        static void Dense(float[] x, float[] w, float[] bias, float[] y, bool squash)
        {
            int index = 0;
            for (int i = 0; i < y.Length; i++)
            {
                double sum = bias[i];
                for (int k = 0; k < x.Length; k++) sum += (double)x[k] * w[index++];
                y[i] = (float)(squash ? Math.Tanh(sum) : sum);
                if (!Finite(y[i])) throw new ArithmeticException("Non-finite output");
            }
        }

        // Writes normalized continuous controls or unmasked discrete logits.
        public void Predict(float[] observations, float[] output)
        {
            if (observations == null || observations.Length != Features)
                throw new ArgumentException("Wrong observation length");
            if (output == null || output.Length != Actions)
                throw new ArgumentException("Wrong output length");
            for (int i = 0; i < observations.Length; i++)
                if (!Finite(observations[i])) throw new ArgumentException("Non-finite observation");
            Dense(observations, w1, b1, first, true);
            Dense(first, w2, b2, second, true);
            Dense(second, w3, b3, output, Continuous);
        }

        // True blocks a choice. Concatenate masks in branch order.
        public int DecideDiscrete(float[] observations, int[] choices, bool[] blocked = null)
        {
            if (Continuous) throw new InvalidOperationException("Use Predict for continuous controls");
            if (choices == null || choices.Length != BranchCount)
                throw new ArgumentException("Expected one output per branch");
            if (blocked != null && blocked.Length != MaskLength)
                throw new ArgumentException("Wrong mask length");
            Predict(observations, logits);
            int best = -1;
            for (int i = 0; i < Actions; i++)
            {
                if (best >= 0 && logits[i] <= logits[best]) continue;
                if (blocked != null && IsBlocked(i, blocked)) continue;
                best = i;
            }
            if (best < 0) throw new ArgumentException("No legal action");
            int id = best;
            for (int j = sizes.Length - 1; j >= 0; j--)
            {
                choices[j] = id % sizes[j];
                id /= sizes[j];
            }
            return best;
        }

        bool IsBlocked(int id, bool[] blocked)
        {
            int offset = MaskLength;
            for (int j = sizes.Length - 1; j >= 0; j--)
            {
                offset -= sizes[j];
                if (blocked[offset + id % sizes[j]]) return true;
                id /= sizes[j];
            }
            return false;
        }
    }
}
