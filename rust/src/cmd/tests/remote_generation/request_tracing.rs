// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::{
    TraceService, TraceServiceServer,
};
use opentelemetry_proto::tonic::collector::trace::v1::{
    ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use opentelemetry_proto::tonic::common::v1::any_value::Value as Attr;
use opentelemetry_proto::tonic::trace::v1::span::SpanKind;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Request, Response, Status};
use vllm_engine_core_client::protocol::output::{EngineCoreEvent, EngineCoreEventType};
use vllm_proto as pb;

use zeromq::{SocketRecv as _, SocketSend as _};

use super::{
    Command, Duration, EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, EngineId,
    RequestBatchOutputs, Result, ZmqMessage, allocate_handshake_port, decode_add_request,
    encode_msgpack, json, serve, spawn_mock_engine_task, timeout, wait_for_server,
};

struct Collector(mpsc::UnboundedSender<ExportTraceServiceRequest>);

#[tonic::async_trait]
impl TraceService for Collector {
    async fn export(
        &self,
        request: Request<ExportTraceServiceRequest>,
    ) -> Result<Response<ExportTraceServiceResponse>, Status> {
        self.0.send(request.into_inner()).unwrap();
        Ok(Response::new(ExportTraceServiceResponse::default()))
    }
}

#[tokio::test]
async fn exports_finished_http_and_grpc_requests() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let endpoint = listener.local_addr()?.to_string();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let collector = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(TraceServiceServer::new(Collector(tx)))
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
    });

    let dir = tempfile::tempdir()?;
    let model = dir.path();
    std::fs::write(
        model.join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )?;
    let socket = model.join("frontend.sock");
    let handshake = allocate_handshake_port("127.0.0.1")?;
    let grpc_port = TcpListener::bind("127.0.0.1:0").await?.local_addr()?.port();
    let mut frontend = serve(
        model,
        &socket,
        "test-model",
        &[
            "--data-parallel-size-local",
            "0",
            "--handshake-port",
            &handshake.to_string(),
            "--grpc-port",
            &grpc_port.to_string(),
            "--otlp-traces-endpoint",
            &endpoint,
        ],
    )?;
    let (stop, engine) = spawn_mock_engine_task(
        format!("tcp://127.0.0.1:{handshake}"),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                for _ in 0..6 {
                    let req = decode_add_request(&dealer.recv().await.unwrap().into_vec());
                    assert!(req.trace_headers.is_none());
                    let reason = if req.external_req_id.as_deref() == Some("cmpl-abort") {
                        EngineCoreFinishReason::Abort
                    } else {
                        EngineCoreFinishReason::Length
                    };
                    for (timestamp, finish_reason) in [(10.0, None), (10.5, Some(reason))] {
                        let outputs: EngineCoreOutputs = RequestBatchOutputs {
                            timestamp,
                            outputs: vec![EngineCoreOutput {
                                request_id: req.request_id.clone(),
                                new_token_ids: vec![31],
                                finish_reason,
                                events: finish_reason.is_none().then(|| {
                                    vec![
                                        EngineCoreEvent {
                                            r#type: EngineCoreEventType::Queued,
                                            timestamp: 8.0,
                                        },
                                        EngineCoreEvent {
                                            r#type: EngineCoreEventType::Scheduled,
                                            timestamp: 9.5,
                                        },
                                    ]
                                }),
                                ..Default::default()
                            }],
                            ..Default::default()
                        }
                        .into();
                        push.send(ZmqMessage::from(encode_msgpack(&outputs).unwrap()))
                            .await
                            .unwrap();
                    }
                }
            })
        },
    );
    let client = wait_for_server(&mut frontend, &socket).await?;
    const PARENT: &str = "00-11111111111111111111111111111111-2222222222222222-01";
    for (id, parent, stream) in [
        ("stream", PARENT, true),
        ("root", "invalid", false),
        (
            "unsampled",
            "00-11111111111111111111111111111111-2222222222222222-00",
            false,
        ),
        ("abort", PARENT, false),
    ] {
        let response = client
            .post("http://localhost/v1/completions")
            .timeout(Duration::from_secs(10))
            .header("x-request-id", id)
            .header("traceparent", parent)
            .header("tracestate", "vendor=one")
            .json(&json!({
                "model": "test-model", "prompt": [21, 43], "max_tokens": 2,
                "stream": stream, "temperature": 0.5, "top_p": 0.75,
                "n": if id == "root" { 2 } else { 1 },
            }))
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        if stream {
            assert!(response.contains("[DONE]"));
        }
    }
    let mut grpc =
        pb::inference_client::InferenceClient::connect(format!("http://127.0.0.1:{grpc_port}"))
            .await?;
    let mut request = Request::new(pb::GenerateRequest {
        request_id: "grpc".to_owned(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: vec![21, 43],
        })),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens: 2,
            ..Default::default()
        }),
        response: Some(pb::ResponseOptions {
            output_text: Some(false),
            ..Default::default()
        }),
        ..Default::default()
    });
    request.metadata_mut().insert("traceparent", PARENT.parse()?);
    timeout(Duration::from_secs(10), grpc.generate(request)).await??;
    drop(grpc);
    drop(client);
    let status = Command::new("kill")
        .args(["-TERM", &frontend.id().unwrap().to_string()])
        .status()
        .await?;
    assert!(status.success());
    assert!(timeout(Duration::from_secs(10), frontend.wait()).await??.success());
    drop(stop);
    engine.await?;
    collector.abort();
    let spans = std::iter::from_fn(|| rx.try_recv().ok())
        .flat_map(|r| r.resource_spans)
        .flat_map(|r| r.scope_spans)
        .flat_map(|s| s.spans)
        .collect::<Vec<_>>();
    let mut ids = Vec::new();
    for span in &spans {
        assert_eq!(span.name, "llm_request");
        assert_eq!(span.kind, SpanKind::Server as i32);
        let attr = |key: &str| {
            span.attributes
                .iter()
                .find(|a| a.key == key)
                .unwrap()
                .value
                .as_ref()
                .unwrap()
                .value
                .as_ref()
                .unwrap()
        };
        let Attr::StringValue(id) = attr("gen_ai.request.id") else {
            panic!()
        };
        ids.push(id.as_str());
        assert_eq!(attr("gen_ai.request.n"), &Attr::IntValue(1));
        match id.as_str() {
            "cmpl-root" => assert!(span.parent_span_id.is_empty()),
            "cmpl-stream" | "grpc" => {
                assert_eq!(span.trace_id, vec![0x11; 16]);
                assert_eq!(span.parent_span_id, vec![0x22; 8]);
            }
            _ => panic!("unexpected request {id}"),
        }
        if id == "cmpl-stream" {
            assert_eq!(span.trace_state, "vendor=one");
            assert_eq!(attr("gen_ai.request.temperature"), &Attr::DoubleValue(0.5));
            assert_eq!(attr("gen_ai.request.top_p"), &Attr::DoubleValue(0.75));
        }
        for key in [
            "gen_ai.request.max_tokens",
            "gen_ai.usage.prompt_tokens",
            "gen_ai.usage.completion_tokens",
        ] {
            assert_eq!(attr(key), &Attr::IntValue(2));
        }
        for (key, expected) in [
            ("time_in_queue", 1.5),
            ("time_in_model_prefill", 0.5),
            ("time_in_model_decode", 0.5),
            ("time_in_model_inference", 1.0),
        ] {
            assert_eq!(
                attr(&format!("gen_ai.latency.{key}")),
                &Attr::DoubleValue(expected)
            );
        }
        let Attr::DoubleValue(e2e) = attr("gen_ai.latency.e2e") else {
            panic!()
        };
        let Attr::DoubleValue(ttft) = attr("gen_ai.latency.time_to_first_token") else {
            panic!()
        };
        assert!(*ttft >= 0.0 && ttft <= e2e);
        assert!(
            ((span.end_time_unix_nano - span.start_time_unix_nano) as f64 * 1e-9 - e2e).abs()
                < 1e-6
        );
    }
    ids.sort_unstable();
    assert_eq!(ids, ["cmpl-root", "cmpl-root", "cmpl-stream", "grpc"]);
    Ok(())
}
