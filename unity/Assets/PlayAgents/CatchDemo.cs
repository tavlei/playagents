using UnityEngine;

namespace PlayAgents
{
    public sealed class CatchDemo : MonoBehaviour
    {
        CatchActor actor;
        int paddle, spark, tick, hits, games;
        float next;
        bool paused;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void StartDemo()
        {
            new GameObject("PlayAgents Catch").AddComponent<CatchDemo>();
        }

        void Start()
        {
            actor = new CatchActor();
            ResetRound();
        }

        void ResetRound()
        {
            paddle = Random.Range(0, CatchRules.Width);
            spark = Random.Range(0, CatchRules.Width);
            tick = 0;
            next = Time.unscaledTime + 0.3f;
        }

        void Update()
        {
            if (paused || actor == null || Time.unscaledTime < next) return;
            if (tick == CatchRules.Horizon) { ResetRound(); return; }
            paddle = actor.Move(paddle, spark, tick++);
            next = Time.unscaledTime + 0.14f;
            if (tick == CatchRules.Horizon)
            {
                games++;
                if (CatchRules.Caught(paddle, spark)) hits++;
                next += 0.45f;
            }
        }

        static void Fill(Rect rect, Color color)
        {
            GUI.color = color;
            GUI.DrawTexture(rect, Texture2D.whiteTexture);
            GUI.color = Color.white;
        }

        void OnGUI()
        {
            if (actor == null) return;
            Fill(new Rect(0, 0, Screen.width, Screen.height), new Color(.035f,.06f,.12f));
            float unit = Mathf.Max(1, Mathf.Min(Screen.width, Screen.height - 96) / 10f);
            float left = (Screen.width - unit * 9) / 2;
            GUI.Label(new Rect(left, 12, 300, 26), $"PLAYAGENTS   /   CATCH      {hits} of {games}");
            for (int i = 0; i < 9; i++)
                Fill(new Rect(left + i * unit, 48, unit - 2, 9 * unit), new Color(.07f,.12f,.21f));
            Fill(new Rect(left + (spark + .32f) * unit, 48 + (tick + .25f) * unit, .36f * unit, .36f * unit), new Color(1,.8f,.32f));
            Fill(new Rect(left + paddle * unit, 48 + 8.7f * unit, unit - 2, .18f * unit), new Color(.3f,.93f,.8f));
            if (GUI.Button(new Rect(left, 64 + unit * 9, 92, 28), paused ? "Resume" : "Pause"))
                paused = !paused;
        }

        void OnDestroy() => actor?.Dispose();
    }
}
