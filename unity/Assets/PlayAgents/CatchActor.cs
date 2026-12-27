using System;
using Unity.InferenceEngine;
using UnityEngine;

namespace PlayAgents
{
    public sealed class CatchActor : IDisposable
    {
        readonly Worker worker;

        public CatchActor()
        {
            var asset = Resources.Load<ModelAsset>("Catch");
            if (!asset) throw new InvalidOperationException("Export Catch.onnx to Assets/PlayAgents/Resources first.");
            worker = new Worker(ModelLoader.Load(asset), BackendType.CPU);
        }

        public int Move(int paddle, int spark, int tick)
        {
            var state = new float[3];
            CatchRules.Observe(paddle, spark, tick, state);
            using var input = new Tensor<float>(new TensorShape(1, 3), state);
            worker.Schedule(input);
            using var logits = ((Tensor<float>)worker.PeekOutput()).ReadbackAndClone();
            int best = 0;
            for (int i = 1; i < 3; i++)
                if (logits[i] > logits[best]) best = i;
            return CatchRules.Move(paddle, best);
        }

        public void Dispose() => worker.Dispose();
    }
}
