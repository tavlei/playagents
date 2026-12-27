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
            for (int start = 0; start < 9; start++)
            for (int target = 0; target < 9; target++)
            {
                int paddle = start;
                for (int tick = 0; tick < 8; tick++)
                    paddle = actor.Move(paddle, target, tick);
                if (paddle == target) hits++;
            }
            Debug.Log($"PlayAgents Catch: {hits}/81");
            if (hits != 81) throw new InvalidOperationException("Expected the reference PPO checkpoint to solve Catch.");
        }
    }
}
