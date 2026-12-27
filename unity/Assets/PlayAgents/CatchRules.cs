using System;

namespace PlayAgents
{
    // Shared by the Unity demo and the standalone training host.
    public static class CatchRules
    {
        public const int Width = 9;
        public const int Horizon = 8;

        public static void Observe(int paddle, int spark, int tick, float[] state)
        {
            state[0] = (float)paddle / (Width - 1);
            state[1] = (float)(spark - paddle) / (Width - 1);
            state[2] = 1f - (float)tick / Horizon;
        }

        public static int Move(int paddle, int action)
        {
            if (action < 0 || action > 2) throw new ArgumentOutOfRangeException(nameof(action));
            return Math.Max(0, Math.Min(Width - 1, paddle + action - 1));
        }

        public static bool Caught(int paddle, int spark) => paddle == spark;
    }
}
