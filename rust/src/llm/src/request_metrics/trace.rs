// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::time::{Duration, UNIX_EPOCH};

use opentelemetry::trace::{Span, SpanKind, Tracer};
use opentelemetry::{Context, KeyValue, global};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;

use super::{RequestLatencies, RequestMetricsTracker};

/// The response stream can be polled on a different runtime after the handler returns.
#[derive(Clone)]
pub(crate) struct RequestTrace {
    parent: Context,
    request_id: String,
    sampling: Option<(f32, f32)>,
}

impl RequestTrace {
    pub(crate) fn capture(request: &EngineCoreRequest) -> Box<Self> {
        Box::new(Self {
            parent: Context::current(),
            request_id: request
                .external_req_id
                .clone()
                .expect("prepared request has an external ID"),
            sampling: request.sampling_params.as_ref().map(|p| (p.temperature, p.top_p)),
        })
    }

    pub(super) fn emit(
        &self,
        stats: &RequestMetricsTracker,
        received_at: f64,
        latency: &RequestLatencies,
    ) {
        let Some(start) = Duration::try_from_secs_f64(stats.arrival_time)
            .ok()
            .and_then(|elapsed| UNIX_EPOCH.checked_add(elapsed))
        else {
            return;
        };
        let mut attributes = vec![
            KeyValue::new("gen_ai.request.id", self.request_id.clone()),
            KeyValue::new("gen_ai.usage.prompt_tokens", i64::from(stats.prompt_len)),
            KeyValue::new(
                "gen_ai.usage.completion_tokens",
                i64::from(stats.num_generation_tokens),
            ),
            KeyValue::new(
                "gen_ai.latency.time_to_first_token",
                stats.first_token_latency,
            ),
            KeyValue::new("gen_ai.latency.e2e", latency.e2e),
            KeyValue::new("gen_ai.latency.time_in_model_decode", latency.decode),
        ];
        if stats.handles.events.is_some() {
            attributes.extend([
                KeyValue::new("gen_ai.latency.time_in_queue", latency.queue),
                KeyValue::new("gen_ai.latency.time_in_model_prefill", latency.prefill),
                KeyValue::new("gen_ai.latency.time_in_model_inference", latency.inference),
            ]);
        }
        if let Some((temperature, top_p)) = self.sampling {
            if temperature != 0.0 {
                attributes.push(KeyValue::new(
                    "gen_ai.request.temperature",
                    f64::from(temperature),
                ));
            }
            if top_p != 0.0 {
                attributes.push(KeyValue::new("gen_ai.request.top_p", f64::from(top_p)));
            }
            if let Some(max_tokens) = stats.max_tokens_param {
                attributes.push(KeyValue::new(
                    "gen_ai.request.max_tokens",
                    i64::from(max_tokens),
                ));
            }
            // Like Python's ParentRequest, each parallel sample is a separate request.
            attributes.push(KeyValue::new("gen_ai.request.n", 1_i64));
        }
        let tracer = global::tracer("vllm.tracing.otel");
        tracer
            .span_builder("llm_request")
            .with_kind(SpanKind::Server)
            .with_start_time(start)
            .with_attributes(attributes)
            .start_with_context(&tracer, &self.parent)
            .end_with_timestamp(UNIX_EPOCH + Duration::from_secs_f64(received_at));
    }
}
