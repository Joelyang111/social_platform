import React, { useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { Pause, Play, Plus, RotateCcw, StepForward } from "lucide-react";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE || "";

function App() {
  const [scenarioId, setScenarioId] = useState("");
  const [status, setStatus] = useState(null);
  const [metrics, setMetrics] = useState([]);
  const [posts, setPosts] = useState([]);
  const [profiles, setProfiles] = useState([]);
  const [todoEvents, setTodoEvents] = useState([]);
  const [evaluation, setEvaluation] = useState(null);
  const [reactionEvaluation, setReactionEvaluation] = useState(null);
  const [topicEvaluation, setTopicEvaluation] = useState(null);
  const [temporalEvaluation, setTemporalEvaluation] = useState(null);
  const [message, setMessage] = useState("Ready.");
  const [configText, setConfigText] = useState(defaultConfigText);
  const [controlText, setControlText] = useState(defaultControlText);
  const [evalConfigText, setEvalConfigText] = useState(defaultEvalConfigText);
  const [reactionEvalConfigText, setReactionEvalConfigText] = useState(
    defaultReactionEvalConfigText,
  );
  const [topicEvalConfigText, setTopicEvalConfigText] = useState(
    defaultTopicEvalConfigText,
  );
  const [temporalEvalConfigText, setTemporalEvalConfigText] = useState(
    defaultTemporalEvalConfigText,
  );
  const [useStubModel, setUseStubModel] = useState(true);

  const canOperate = Boolean(scenarioId);
  const latestMetrics = useMemo(() => metrics.at(-1) || null, [metrics]);
  const parsedConfig = useMemo(() => parseJson(configText), [configText]);
  const parsedEvalConfig = useMemo(
    () => parseJson(evalConfigText),
    [evalConfigText],
  );
  const parsedReactionEvalConfig = useMemo(
    () => parseJson(reactionEvalConfigText),
    [reactionEvalConfigText],
  );
  const parsedTopicEvalConfig = useMemo(
    () => parseJson(topicEvalConfigText),
    [topicEvalConfigText],
  );
  const parsedTemporalEvalConfig = useMemo(
    () => parseJson(temporalEvalConfigText),
    [temporalEvalConfigText],
  );

  async function createScenario() {
    if (parsedConfig.error) {
      setMessage(`Config JSON error: ${parsedConfig.error}`);
      return;
    }
    const config = parsedConfig.value;
    const data = await api("/api/scenarios", {
      method: "POST",
      body: JSON.stringify({ config, stub_model: useStubModel }),
    });
    setScenarioId(data.scenario_id);
    setStatus(null);
    setMetrics([]);
    setPosts([]);
    setProfiles([]);
    setTodoEvents([]);
    setEvaluation(null);
    setReactionEvaluation(null);
    setTopicEvaluation(null);
    setTemporalEvaluation(null);
    setMessage(
      `Created ${useStubModel ? "stub" : "real"} scenario ${data.scenario_id}`,
    );
    await Promise.all([
      refreshProfiles(data.scenario_id),
      refreshTodoEvents(data.scenario_id),
    ]);
  }

  function formatConfig() {
    if (parsedConfig.error) {
      setMessage(`Config JSON error: ${parsedConfig.error}`);
      return;
    }
    setConfigText(JSON.stringify(parsedConfig.value, null, 2));
  }

  function formatEvalConfig() {
    if (parsedEvalConfig.error) {
      setMessage(`Evaluation JSON error: ${parsedEvalConfig.error}`);
      return;
    }
    setEvalConfigText(JSON.stringify(parsedEvalConfig.value, null, 2));
  }

  function formatReactionEvalConfig() {
    if (parsedReactionEvalConfig.error) {
      setMessage(`Reaction evaluation JSON error: ${parsedReactionEvalConfig.error}`);
      return;
    }
    setReactionEvalConfigText(
      JSON.stringify(parsedReactionEvalConfig.value, null, 2),
    );
  }

  function formatTopicEvalConfig() {
    if (parsedTopicEvalConfig.error) {
      setMessage(`Topic evaluation JSON error: ${parsedTopicEvalConfig.error}`);
      return;
    }
    setTopicEvalConfigText(JSON.stringify(parsedTopicEvalConfig.value, null, 2));
  }

  function formatTemporalEvalConfig() {
    if (parsedTemporalEvalConfig.error) {
      setMessage(
        `Temporal evaluation JSON error: ${parsedTemporalEvalConfig.error}`,
      );
      return;
    }
    setTemporalEvalConfigText(
      JSON.stringify(parsedTemporalEvalConfig.value, null, 2),
    );
  }

  async function stepScenario() {
    const data = await api(`/api/scenarios/${scenarioId}/step`, {
      method: "POST",
    });
    setMessage(`Completed step ${data.step}`);
    await refreshAll();
  }

  async function startScenario() {
    await api(`/api/scenarios/${scenarioId}/start`, { method: "POST" });
    setMessage("Scenario is running.");
    await refreshStatus();
    setTimeout(refreshAll, 500);
  }

  async function pauseScenario() {
    await api(`/api/scenarios/${scenarioId}/pause`, { method: "POST" });
    setMessage("Paused.");
    await refreshStatus();
  }

  async function resumeScenario() {
    await api(`/api/scenarios/${scenarioId}/resume`, { method: "POST" });
    setMessage("Scenario resumed.");
    await refreshStatus();
  }

  async function addControlEvent() {
    const event = JSON.parse(controlText);
    await api(`/api/scenarios/${scenarioId}/events`, {
      method: "POST",
      body: JSON.stringify({ event }),
    });
    setMessage("Runtime control event added.");
    await Promise.all([refreshStatus(), refreshTodoEvents()]);
  }

  async function runPersonalityEvaluation() {
    if (parsedEvalConfig.error) {
      setMessage(`Evaluation JSON error: ${parsedEvalConfig.error}`);
      return;
    }
    const data = await api(
      `/api/scenarios/${scenarioId}/evaluations/personality-stability`,
      {
        method: "POST",
        body: JSON.stringify(parsedEvalConfig.value),
      },
    );
    setEvaluation(data);
    setMessage(
      `Personality stability evaluated: ${data.summary?.evaluated_agents ?? 0}/${data.summary?.target_agents ?? 0}`,
    );
  }

  async function runReactionEvaluation() {
    if (parsedReactionEvalConfig.error) {
      setMessage(`Reaction evaluation JSON error: ${parsedReactionEvalConfig.error}`);
      return;
    }
    const data = await api(
      `/api/scenarios/${scenarioId}/evaluations/kol-reaction-fidelity`,
      {
        method: "POST",
        body: JSON.stringify(parsedReactionEvalConfig.value),
      },
    );
    setReactionEvaluation(data);
    setMessage(
      `KOL reaction fidelity evaluated: ${data.summary?.evaluated_cases ?? 0}/${data.summary?.cases ?? 0}`,
    );
  }

  async function runTopicEvaluation() {
    if (parsedTopicEvalConfig.error) {
      setMessage(`Topic evaluation JSON error: ${parsedTopicEvalConfig.error}`);
      return;
    }
    const data = await api(
      `/api/scenarios/${scenarioId}/evaluations/topic-heat-curve`,
      {
        method: "POST",
        body: JSON.stringify(parsedTopicEvalConfig.value),
      },
    );
    setTopicEvaluation(data);
    setMessage(
      `Topic heat curve evaluated: ${data.summary?.topics ?? 0} topics`,
    );
  }

  async function runTemporalEvaluation() {
    if (parsedTemporalEvalConfig.error) {
      setMessage(
        `Temporal evaluation JSON error: ${parsedTemporalEvalConfig.error}`,
      );
      return;
    }
    const data = await api(
      `/api/scenarios/${scenarioId}/evaluations/temporal-statement-matching`,
      {
        method: "POST",
        body: JSON.stringify(parsedTemporalEvalConfig.value),
      },
    );
    setTemporalEvaluation(data);
    setMessage(
      `Temporal statement matching evaluated: ${data.summary?.matched_statements ?? 0}/${data.summary?.real_statements ?? 0}`,
    );
  }

  async function refreshAll() {
    await Promise.all([
      refreshStatus(),
      refreshMetrics(),
      refreshPosts(),
      refreshProfiles(),
      refreshTodoEvents(),
      refreshEvaluation(),
      refreshReactionEvaluation(),
      refreshTopicEvaluation(),
      refreshTemporalEvaluation(),
    ]);
  }

  async function refreshStatus() {
    if (!scenarioId) return;
    const data = await api(`/api/scenarios/${scenarioId}/status`);
    setStatus(data);
  }

  async function refreshMetrics() {
    if (!scenarioId) return;
    const data = await api(`/api/scenarios/${scenarioId}/metrics`);
    setMetrics(data.metrics || []);
  }

  async function refreshPosts() {
    if (!scenarioId) return;
    const data = await api(`/api/scenarios/${scenarioId}/posts`);
    setPosts(data.posts || []);
  }

  async function refreshProfiles(id = scenarioId) {
    if (!id) return;
    const data = await api(`/api/scenarios/${id}/profiles`);
    setProfiles(data.profiles || []);
  }

  async function refreshTodoEvents(id = scenarioId) {
    if (!id) return;
    const data = await api(`/api/scenarios/${id}/events/todo`);
    setTodoEvents(data.events || []);
  }

  async function refreshEvaluation(id = scenarioId) {
    if (!id) return;
    const data = await api(
      `/api/scenarios/${id}/evaluations/personality-stability/latest`,
    );
    if (data.evaluation) {
      setEvaluation(data.evaluation);
    }
  }

  async function refreshReactionEvaluation(id = scenarioId) {
    if (!id) return;
    const data = await api(
      `/api/scenarios/${id}/evaluations/kol-reaction-fidelity/latest`,
    );
    if (data.evaluation) {
      setReactionEvaluation(data.evaluation);
    }
  }

  async function refreshTopicEvaluation(id = scenarioId) {
    if (!id) return;
    const data = await api(
      `/api/scenarios/${id}/evaluations/topic-heat-curve/latest`,
    );
    if (data.evaluation) {
      setTopicEvaluation(data.evaluation);
    }
  }

  async function refreshTemporalEvaluation(id = scenarioId) {
    if (!id) return;
    const data = await api(
      `/api/scenarios/${id}/evaluations/temporal-statement-matching/latest`,
    );
    if (data.evaluation) {
      setTemporalEvaluation(data.evaluation);
    }
  }

  return (
    <main className="app">
      <section className="header">
        <div>
          <p className="eyebrow">OASIS Scenario Console</p>
          <h1>Configure, run, and inspect event-driven simulations.</h1>
        </div>
        <button onClick={refreshAll} disabled={!canOperate}>
          <RotateCcw size={16} /> Refresh
        </button>
      </section>

      <section className="grid">
        <section className="panel">
          <div className="panel-heading">
            <h2>Experiment Config</h2>
            <button className="secondary" onClick={formatConfig}>
              Format JSON
            </button>
          </div>
          {parsedConfig.error && (
            <p className="error">Config JSON error: {parsedConfig.error}</p>
          )}
          <textarea
            value={configText}
            onChange={(event) => setConfigText(event.target.value)}
            spellCheck="false"
          />
          <label className="mode-toggle">
            <input
              type="checkbox"
              checked={useStubModel}
              onChange={(event) => setUseStubModel(event.target.checked)}
            />
            Use stub model
          </label>
          <button onClick={createScenario}>
            <Plus size={16} /> Create Scenario
          </button>
        </section>

        <section className="panel">
          <h2>Simulation Control</h2>
          <div className="status">
            <span>Scenario</span>
            <strong>{scenarioId || "not created"}</strong>
            <span>State</span>
            <strong>{status?.state || "idle"}</strong>
            <span>Step</span>
            <strong>
              {status ? `${status.current_step}/${status.total_steps}` : "-"}
            </strong>
          </div>
          <div className="toolbar">
            <button onClick={startScenario} disabled={!canOperate}>
              <Play size={16} /> Run
            </button>
            <button onClick={stepScenario} disabled={!canOperate}>
              <StepForward size={16} /> Step
            </button>
            <button onClick={pauseScenario} disabled={!canOperate}>
              <Pause size={16} /> Pause
            </button>
            <button onClick={resumeScenario} disabled={!canOperate}>
              Resume
            </button>
          </div>
          <p className="message">{message}</p>
          {latestMetrics && (
            <div className="metric-strip">
              <Metric label="Posts" value={latestMetrics.total_posts} />
              <Metric label="KOL Posts" value={latestMetrics.kol_posts} />
              <Metric label="News Posts" value={latestMetrics.news_posts} />
              <Metric label="Active" value={latestMetrics.active_agents} />
            </div>
          )}
        </section>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <h2>Evaluation: Personality Stability</h2>
          <button className="secondary" onClick={formatEvalConfig}>
            Format JSON
          </button>
        </div>
        {parsedEvalConfig.error && (
          <p className="error">Evaluation JSON error: {parsedEvalConfig.error}</p>
        )}
        <textarea
          value={evalConfigText}
          onChange={(event) => setEvalConfigText(event.target.value)}
          spellCheck="false"
        />
        <button onClick={runPersonalityEvaluation} disabled={!canOperate}>
          Run Personality Stability
        </button>
        {evaluation?.summary && (
          <>
            <div className="metric-strip evaluation-metrics">
              <Metric
                label="Avg Score"
                value={formatScore(evaluation.summary.average_score)}
              />
              <Metric
                label="Coverage"
                value={formatScore(evaluation.summary.coverage)}
              />
              <Metric
                label="Adjusted"
                value={formatScore(evaluation.summary.coverage_adjusted_score)}
              />
              <Metric
                label="Evaluated"
                value={`${evaluation.summary.evaluated_agents ?? 0}/${evaluation.summary.target_agents ?? 0}`}
              />
            </div>
            <div className="table evaluation-table">
              <div className="row head eval-row">
                <span>Agent</span>
                <span>Name</span>
                <span>Score</span>
                <span>Level</span>
                <span>Expressions</span>
                <span>Reason</span>
              </div>
              {(evaluation.results || []).map((item) => (
                <div className="row eval-row" key={item.agent_id}>
                  <span>{item.agent_id}</span>
                  <span>{item.name || item.user_name || "-"}</span>
                  <span>{formatScore(item.personality_stability_score)}</span>
                  <span>{item.level || "-"}</span>
                  <span>{item.valid_expression_count ?? 0}</span>
                  <span>{item.reasoning_summary || "-"}</span>
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      <section className="panel">
        <div className="panel-heading">
          <h2>Evaluation: KOL Reaction Fidelity</h2>
          <button className="secondary" onClick={formatReactionEvalConfig}>
            Format JSON
          </button>
        </div>
        {parsedReactionEvalConfig.error && (
          <p className="error">
            Reaction evaluation JSON error: {parsedReactionEvalConfig.error}
          </p>
        )}
        <textarea
          value={reactionEvalConfigText}
          onChange={(event) => setReactionEvalConfigText(event.target.value)}
          spellCheck="false"
        />
        <button onClick={runReactionEvaluation} disabled={!canOperate}>
          Run KOL Reaction Fidelity
        </button>
        {reactionEvaluation?.summary && (
          <>
            <div className="metric-strip evaluation-metrics">
              <Metric
                label="Avg Score"
                value={formatScore(reactionEvaluation.summary.average_score)}
              />
              <Metric
                label="Coverage"
                value={formatScore(reactionEvaluation.summary.coverage)}
              />
              <Metric
                label="Cases"
                value={`${reactionEvaluation.summary.evaluated_cases ?? 0}/${reactionEvaluation.summary.cases ?? 0}`}
              />
              <Metric
                label="Failed"
                value={
                  (reactionEvaluation.summary.generation_failed_cases ?? 0) +
                  (reactionEvaluation.summary.judge_failed_cases ?? 0)
                }
              />
            </div>
            <div className="table evaluation-table">
              <div className="row head reaction-row">
                <span>KOL</span>
                <span>Topic</span>
                <span>Score</span>
                <span>Generated</span>
                <span>Real Statement</span>
                <span>Reason</span>
              </div>
              {(reactionEvaluation.results || []).map((item) => (
                <div className="row reaction-row" key={item.case_id}>
                  <span>{item.name || item.user_name || item.legacy_user_id || "-"}</span>
                  <span>{item.topic || "-"}</span>
                  <span>{formatScore(item.overall_score)}</span>
                  <span>{item.generated_content || "-"}</span>
                  <span>{item.target_statement || "-"}</span>
                  <span>{item.reasoning_summary || "-"}</span>
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      <section className="panel">
        <div className="panel-heading">
          <h2>Evaluation: Topic Heat Curve</h2>
          <button className="secondary" onClick={formatTopicEvalConfig}>
            Format JSON
          </button>
        </div>
        {parsedTopicEvalConfig.error && (
          <p className="error">
            Topic evaluation JSON error: {parsedTopicEvalConfig.error}
          </p>
        )}
        <textarea
          value={topicEvalConfigText}
          onChange={(event) => setTopicEvalConfigText(event.target.value)}
          spellCheck="false"
        />
        <button onClick={runTopicEvaluation} disabled={!canOperate}>
          Run Topic Heat Curve
        </button>
        {topicEvaluation?.summary && (
          <>
            <div className="metric-strip evaluation-metrics">
              <Metric
                label="Overall"
                value={formatScore(topicEvaluation.summary.overall_score)}
              />
              <Metric
                label="Avg Topic"
                value={formatScore(topicEvaluation.summary.average_score)}
              />
              <Metric
                label="Distribution"
                value={formatScore(
                  topicEvaluation.summary.topic_distribution_similarity,
                )}
              />
              <Metric label="Topics" value={topicEvaluation.summary.topics ?? 0} />
            </div>
            <div className="table evaluation-table">
              <div className="row head topic-row">
                <span>Topic</span>
                <span>Score</span>
                <span>Shape</span>
                <span>Peak</span>
                <span>Volume</span>
                <span>Real</span>
                <span>Sim</span>
                <span>Bins</span>
              </div>
              {(topicEvaluation.results || []).map((item) => (
                <div className="row topic-row" key={item.topic}>
                  <span>{item.topic}</span>
                  <span>{formatScore(item.overall_score)}</span>
                  <span>{formatScore(item.shape_similarity)}</span>
                  <span>{formatScore(item.peak_time_similarity)}</span>
                  <span>{formatScore(item.volume_similarity)}</span>
                  <span>{item.real_volume ?? 0}</span>
                  <span>{item.simulated_volume ?? 0}</span>
                  <span>{formatCurve(item.bins, item.real_curve, item.simulated_curve)}</span>
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      <section className="panel">
        <div className="panel-heading">
          <h2>Evaluation: Temporal Statement Matching</h2>
          <button className="secondary" onClick={formatTemporalEvalConfig}>
            Format JSON
          </button>
        </div>
        {parsedTemporalEvalConfig.error && (
          <p className="error">
            Temporal evaluation JSON error: {parsedTemporalEvalConfig.error}
          </p>
        )}
        <textarea
          value={temporalEvalConfigText}
          onChange={(event) => setTemporalEvalConfigText(event.target.value)}
          spellCheck="false"
        />
        <button onClick={runTemporalEvaluation} disabled={!canOperate}>
          Run Temporal Statement Matching
        </button>
        {temporalEvaluation?.summary && (
          <>
            <div className="metric-strip evaluation-metrics">
              <Metric
                label="Avg Score"
                value={formatScore(temporalEvaluation.summary.average_score)}
              />
              <Metric
                label="Coverage"
                value={formatScore(temporalEvaluation.summary.coverage)}
              />
              <Metric
                label="Adjusted"
                value={formatScore(
                  temporalEvaluation.summary.coverage_adjusted_score,
                )}
              />
              <Metric
                label="Matched"
                value={`${temporalEvaluation.summary.matched_statements ?? 0}/${temporalEvaluation.summary.real_statements ?? 0}`}
              />
            </div>
            <div className="table evaluation-table">
              <div className="row head temporal-row">
                <span>Real KOL</span>
                <span>Topic</span>
                <span>Real Time</span>
                <span>Score</span>
                <span>T/A/K/C/S</span>
                <span>Matched Actor</span>
                <span>Matched Time</span>
                <span>Matched Content</span>
              </div>
              {(temporalEvaluation.results || []).map((item) => (
                <div className="row temporal-row" key={item.case_id}>
                  <span>{item.real_name || item.real_legacy_user_id || "-"}</span>
                  <span>{item.real_topic || "-"}</span>
                  <span>{item.real_date || "-"}</span>
                  <span>{formatScore(item.match_score)}</span>
                  <span>{formatComponentScores(item.scores)}</span>
                  <span>
                    {item.simulated_statement?.user_name ||
                      item.simulated_statement?.name ||
                      "-"}
                  </span>
                  <span>{item.simulated_statement?.time_bin || "-"}</span>
                  <span>{item.simulated_statement?.content || "-"}</span>
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      <section className="grid">
        <section className="panel">
          <h2>Runtime Node Control</h2>
          <textarea
            value={controlText}
            onChange={(event) => setControlText(event.target.value)}
            spellCheck="false"
          />
          <button onClick={addControlEvent} disabled={!canOperate}>
            <Plus size={16} /> Add Event
          </button>
        </section>

        <section className="panel">
          <h2>Step Metrics</h2>
          <div className="table">
            <div className="row head">
              <span>Step</span>
              <span>Posts</span>
              <span>KOL</span>
              <span>News</span>
              <span>Active</span>
            </div>
            {metrics.map((item) => (
              <div className="row" key={item.step}>
                <span>{item.step}</span>
                <span>{item.total_posts}</span>
                <span>{item.kol_posts}</span>
                <span>{item.news_posts}</span>
                <span>{item.active_agents}</span>
              </div>
            ))}
          </div>
        </section>
      </section>

      <section className="grid">
        <section className="panel">
          <div className="panel-heading">
            <h2>Participant Profiles</h2>
            <span className="count-pill">{profiles.length}</span>
          </div>
          <div className="profiles">
            {profiles.length === 0 && (
              <p className="empty-state">Create a scenario to inspect users.</p>
            )}
            {profiles.map((profile) => (
              <article key={profile.agent_id} className="profile-card">
                <div className="post-meta">
                  <strong>{profile.user_name || `agent_${profile.agent_id}`}</strong>
                  <span className="post-type">{profile.role || "pending"}</span>
                  <span>agent {profile.agent_id}</span>
                  {profile.user_id !== null && profile.user_id !== undefined && (
                    <span>user {profile.user_id}</span>
                  )}
                </div>
                <div className="profile-title">
                  <span>{profile.name || "Unnamed"}</span>
                  <span>followers {profile.followers_count ?? 0}</span>
                </div>
                {profile.bio && <p>{profile.bio}</p>}
                {profile.profile && <p className="profile-text">{profile.profile}</p>}
                <div className="profile-facts">
                  {profile.metadata?.source && <span>{profile.metadata.source}</span>}
                  {profile.metadata?.age && <span>age {profile.metadata.age}</span>}
                  {profile.metadata?.gender && <span>{profile.metadata.gender}</span>}
                  {profile.metadata?.mbti && <span>{profile.metadata.mbti}</span>}
                  {profile.metadata?.country && <span>{profile.metadata.country}</span>}
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <h2>Event To Happen</h2>
            <span className="count-pill">{todoEvents.length}</span>
          </div>
          <div className="events-list">
            {todoEvents.length === 0 && (
              <p className="empty-state">No pending future events.</p>
            )}
            {todoEvents.map((event) => (
              <article key={event.event_id} className="event-card">
                <div className="post-meta">
                  <strong>{event.type}</strong>
                  <span className="post-type">{event.status}</span>
                  <span>step {event.step ?? "-"}</span>
                  <span>
                    {event.steps_until === 0
                      ? "due now"
                      : `${event.steps_until ?? "-"} steps left`}
                  </span>
                </div>
                {event.content && <p>{event.content}</p>}
                {event.action_type && (
                  <div className="post-submeta">
                    <span>agent {event.agent_id}</span>
                    <span>{event.action_type}</span>
                  </div>
                )}
                {event.args && Object.keys(event.args).length > 0 && (
                  <pre className="mini-json">
                    {JSON.stringify(event.args, null, 2)}
                  </pre>
                )}
              </article>
            ))}
          </div>
        </section>
      </section>

      <section className="panel">
        <h2>Recent Posts</h2>
        <div className="posts">
          {posts.map((post) => (
            <article key={post.post_id}>
              <div className="post-meta">
                <strong>#{post.post_id}</strong>
                <span className="post-type">{post.post_type || "post"}</span>
                <span>{formatPostTime(post.created_at)}</span>
                <span>{post.user_name || `user_${post.user_id}`}</span>
                {post.role && <span>{post.role}</span>}
              </div>
              {post.original_post_id && (
                <div className="post-submeta">
                  <span>original #{post.original_post_id}</span>
                  <span>
                    by {post.original_user_name || `user_${post.original_user_id}`}
                  </span>
                </div>
              )}
              {post.quote_content && (
                <p className="quote-content">Quote: {post.quote_content}</p>
              )}
              <p>{post.content || "(empty repost)"}</p>
              <div className="post-stats">
                <span>likes {post.num_likes ?? 0}</span>
                <span>dislikes {post.num_dislikes ?? 0}</span>
                <span>shares {post.num_shares ?? 0}</span>
                <span>reports {post.num_reports ?? 0}</span>
                <span>comments {post.comment_count ?? 0}</span>
              </div>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}

function Metric({ label, value }) {
  return (
    <div>
      <span>{label}</span>
      <strong>{value ?? 0}</strong>
    </div>
  );
}

function parseJson(text) {
  try {
    return { value: JSON.parse(text), error: "" };
  } catch (error) {
    return { value: null, error: error.message };
  }
}

function formatPostTime(value) {
  if (value === null || value === undefined || value === "") {
    return "time -";
  }
  return `step/time ${value}`;
}

function formatScore(value) {
  if (value === null || value === undefined) {
    return "-";
  }
  if (typeof value === "number") {
    return value.toFixed(3);
  }
  return value;
}

function formatCurve(bins = [], realCurve = [], simulatedCurve = []) {
  if (!bins.length) {
    return "-";
  }
  return bins
    .map((bin, index) => `${bin}: ${realCurve[index] ?? 0}/${simulatedCurve[index] ?? 0}`)
    .join(" | ");
}

function formatComponentScores(scores = {}) {
  if (!scores || Object.keys(scores).length === 0) {
    return "-";
  }
  return [
    scores.time,
    scores.actor,
    scores.topic,
    scores.content,
    scores.stance,
  ]
    .map((value) => formatScore(value))
    .join("/");
}

async function api(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text);
  }
  return response.json();
}

const defaultConfigText = JSON.stringify(
  {
    name: "scenario_console_demo",
    database_path: "data/scenario_console_demo.db",
    profile_path: "data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv",
    simulation: {
      total_steps: 10,
      step_minutes: 10,
      start_time: "2026-01-01T09:00:00",
      recsys_type: "random",
      max_llm_agents_per_step: 2,
      llm_concurrency: 128,
      news_exposure_ratio: 0.3,
      random_seed: 42,
    },
    audience: {
      enabled: true,
      kol_profile_path: "data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv",
      kol_count: 20,
      ordinary_count: 40,
      generated_user_source: "oasis_reddit_generator",
      generated_user_seed: 42,
      generator_max_workers: 4,
    },
    kol: {
      min_followers: 10000,
      max_followers: 100000,
      active_multiplier: 2.0,
      exposure_multiplier: 1.5,
      post_tendency: 1.5,
    },
    events: [
      {
        type: "news_event",
        step: 0,
        content: "News update: a new public incident is drawing attention.",
      },
    ],
  },
  null,
  2,
);

const defaultControlText = JSON.stringify(
  {
    type: "node_control",
    step: 1,
    agent_id: 0,
    action_type: "create_post",
    args: {
      content: "I am watching this incident closely.",
    },
  },
  null,
  2,
);

const defaultEvalConfigText = JSON.stringify(
  {
    target_roles: ["kol"],
    min_posts: 1,
    max_posts_per_agent: 10,
    max_comments_per_agent: 10,
    reference_records_path:
      "/home/yangj/超大规模传播平台/美伊战争数据集/us_iran_kol_statements_profiles(1).json",
    judge_stub: false,
    judge_concurrency: 1,
    max_agents: null,
  },
  null,
  2,
);

const defaultReactionEvalConfigText = JSON.stringify(
  {
    reference_records_path:
      "/home/yangj/超大规模传播平台/美伊战争数据集/us_iran_kol_statements_profiles(1).json",
    target_roles: ["kol"],
    target_kol_ids: null,
    topic_filter: null,
    event_context: "Iran black rain / health risk event context.",
    event_context_by_topic: {},
    max_cases: 20,
    max_history_statements: 10,
    max_feed_items: 30,
    generator_stub: false,
    judge_stub: false,
    generator_concurrency: 1,
    judge_concurrency: 1,
  },
  null,
  2,
);

const defaultTopicEvalConfigText = JSON.stringify(
  {
    reference_records_path:
      "/home/yangj/超大规模传播平台/美伊战争数据集/us_iran_kol_statements_profiles(1).json",
    time_bin: "day",
    topic_filter: null,
    include_comments: true,
    include_reposts: true,
    include_news_posts: true,
    min_topic_confidence: 0.1,
    max_topics: null,
    max_examples_per_topic: 5,
  },
  null,
  2,
);

const defaultTemporalEvalConfigText = JSON.stringify(
  {
    reference_records_path:
      "/home/yangj/超大规模传播平台/美伊战争数据集/us_iran_kol_statements_profiles(1).json",
    topic_filter: null,
    target_kol_ids: null,
    include_comments: true,
    include_reposts: true,
    include_news_posts: false,
    min_match_score: 0.5,
    max_real_statements: null,
    max_candidates_per_statement: null,
    top_k_candidates: 3,
    time_score_mode: "discrete",
    time_decay_lambda: 0.7,
    weights: {
      time: 0.25,
      actor: 0.2,
      topic: 0.2,
      content: 0.25,
      stance: 0.1,
    },
  },
  null,
  2,
);

createRoot(document.getElementById("root")).render(<App />);
