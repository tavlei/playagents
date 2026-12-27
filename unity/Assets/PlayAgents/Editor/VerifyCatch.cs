using System;
using UnityEngine;

namespace PlayAgents
{
    public static class VerifyCatch
    {
        public static void Run()
        {
            using var actor = new CatchActor();
            int hits = 0;
            for (int start = 0; start < CatchRules.Width; start++)
            for (int target = 0; target < CatchRules.Width; target++)
            {
                int paddle = start;
                for (int tick = 0; tick < CatchRules.Horizon; tick++)
                    paddle = actor.Move(paddle, target, tick);
                if (CatchRules.Caught(paddle, target)) hits++;
            }
            Debug.Log($"PlayAgents Catch: {hits}/81");
            if (hits != 81) throw new InvalidOperationException("Expected the reference PPO checkpoint to solve Catch.");
        }
    }
}
