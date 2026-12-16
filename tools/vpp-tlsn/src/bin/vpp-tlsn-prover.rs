use std::future::IntoFuture;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use futures::io::{AsyncReadExt as _, AsyncWriteExt as _};
use http_body_util::Full;
use hyper::{Method, Request, body::Bytes};
use hyper_util::rt::TokioIo;
use tokio::net::TcpStream;
use tokio_util::compat::{FuturesAsyncReadCompatExt, TokioAsyncReadCompatExt};

use tlsn::{
    Session,
    attestation::{
        Attestation, CryptoProvider,
        presentation::Presentation,
        request::{Request as AttestationRequest, RequestConfig},
    },
    config::{
        prove::ProveConfig, prover::ProverConfig, tls::TlsClientConfig,
        tls_commit::mpc::MpcTlsConfig,
    },
    connection::{HandshakeData, ServerName},
    prover::ProverOutput,
    transcript::TranscriptCommitConfig,
};
use tlsn_formats::http::{DefaultHttpCommitter, HttpCommit, HttpTranscript};

#[derive(Parser, Debug)]
#[command(
    name = "vpp-tlsn-prover",
    about = "VPP TLSNotary MPC-TLS Prover (key & prompt redacting)"
)]
struct Args {
    /// Target HTTPS URL (e.g. https://api.openai.com/v1/chat/completions)
    #[arg(long)]
    url: String,

    /// Expected TLS server name (SNI / certificate DNS name)
    #[arg(long)]
    server_name: String,

    /// Notary TCP address (e.g. 127.0.0.1:7047 or tcp://127.0.0.1:7047)
    #[arg(long)]
    notary_url: String,

    /// HTTP request headers whose values must be redacted from the presentation
    #[arg(long = "redact-header")]
    redact_headers: Vec<String>,

    /// JSON request keys whose values must be redacted (entire request body is redacted)
    #[arg(long = "redact-json-key")]
    redact_json_keys: Vec<String>,

    /// Path to JSON request body file
    #[arg(long)]
    request_file: PathBuf,

    /// Output path for the serialized TLSNotary .tlsn Presentation
    #[arg(long)]
    output_presentation: PathBuf,

    /// Output path for the raw HTTP response body JSON
    #[arg(long)]
    output_response: PathBuf,

    /// Optional HTTP method (default POST; use GET if request file is empty)
    #[arg(long, default_value = "POST")]
    method: String,

    /// Optional DER CA cert path for local TLS testing (or env VPP_TLSN_CA_CERT_DER)
    #[arg(long)]
    ca_cert_der: Option<PathBuf>,

    /// Maximum sent bytes budget for MPC-TLS preprocessing
    #[arg(long, default_value_t = 16384)]
    max_sent_data: usize,

    /// Maximum received bytes budget for MPC-TLS preprocessing
    #[arg(long, default_value_t = 32768)]
    max_recv_data: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let parsed = vpp_tlsn::parse_https_url(&args.url)?;
    let notary_addr = vpp_tlsn::parse_notary_addr(&args.notary_url);

    let req_bytes = std::fs::read(&args.request_file)
        .with_context(|| format!("failed to read request file {}", args.request_file.display()))?;
    let api_key = std::env::var("VPP_TLSN_API_KEY").ok().filter(|s| !s.is_empty());

    let ca_path = args
        .ca_cert_der
        .or_else(|| std::env::var("VPP_TLSN_CA_CERT_DER").ok().map(PathBuf::from));
    let root_store = vpp_tlsn::load_root_store(ca_path.as_deref())?;

    // 1. Connect to notary over TCP and start MPC-TLS session.
    let notary_socket = TcpStream::connect(&notary_addr)
        .await
        .with_context(|| format!("failed connecting to notary at {notary_addr}"))?;
    notary_socket.set_nodelay(true)?;

    let session = Session::new(notary_socket.compat());
    let (driver, mut handle) = session.split();
    let driver_task = tokio::spawn(driver);

    let prover = handle
        .new_prover(ProverConfig::builder().build()?)?
        .commit(
            MpcTlsConfig::builder()
                .max_sent_data(args.max_sent_data)
                .max_recv_data(args.max_recv_data)
                .build()?,
        )
        .await?;

    // 2. Connect to target HTTPS server.
    let connect_host = std::env::var("VPP_TLSN_CONNECT_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| parsed.host.clone());
    let server_socket = TcpStream::connect((connect_host.as_str(), parsed.port))
        .await
        .with_context(|| format!("failed connecting to {}:{}", connect_host, parsed.port))?;
    server_socket.set_nodelay(true)?;

    let (tls_connection, prover) = prover.connect(
        TlsClientConfig::builder()
            .server_name(ServerName::Dns(args.server_name.as_str().try_into()?))
            .root_store(root_store)
            .build()?,
        server_socket.compat(),
    )?;
    let tls_connection = TokioIo::new(tls_connection.compat());
    let prover_task = tokio::spawn(prover.into_future());

    // 3. Send HTTP/1.1 request over the MPC-TLS connection.
    let (mut request_sender, connection) =
        hyper::client::conn::http1::handshake(tls_connection).await?;
    tokio::spawn(connection);

    let method: Method = args.method.parse().context("invalid HTTP method")?;
    let host_header = if parsed.port == 443 {
        args.server_name.clone()
    } else {
        format!("{}:{}", args.server_name, parsed.port)
    };

    let mut req_builder = Request::builder()
        .method(method)
        .uri(&parsed.path_and_query)
        .header("Host", host_header)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json")
        .header("Accept-Encoding", "identity")
        .header("Connection", "close")
        .header("User-Agent", "vpp-tlsn-prover/0.1");

    if let Some(ref key) = api_key {
        req_builder = req_builder.header("Authorization", format!("Bearer {key}"));
    }

    let request = req_builder.body(Full::new(Bytes::from(req_bytes)))?;
    let response = request_sender.send_request(request).await?;
    let status = response.status();
    if !status.is_success() {
        anyhow::bail!("target server returned non-2xx HTTP status: {status}");
    }

    let mut prover = prover_task.await??;

    // 4. Parse HTTP transcript & commit via DefaultHttpCommitter.
    let transcript = HttpTranscript::parse(prover.transcript())?;
    let response_body = transcript
        .responses
        .first()
        .and_then(|r| r.body.as_ref())
        .ok_or_else(|| anyhow::anyhow!("HTTP response missing body"))?;
    let body_bytes = response_body.content_data();

    let mut commit_builder = TranscriptCommitConfig::builder(prover.transcript());
    DefaultHttpCommitter::default().commit_transcript(&mut commit_builder, &transcript)?;
    let transcript_commit = commit_builder.build()?;

    let mut req_cfg_builder = RequestConfig::builder();
    req_cfg_builder.transcript_commit(transcript_commit);
    let request_config = req_cfg_builder.build()?;

    let mut prove_builder = ProveConfig::builder(prover.transcript());
    if let Some(config) = request_config.transcript_commit() {
        prove_builder.transcript_commit(config.clone());
    }
    let disclosure_config = prove_builder.build()?;

    let ProverOutput {
        transcript_commitments,
        transcript_secrets,
        ..
    } = prover.prove(&disclosure_config).await?;

    let prover_transcript = prover.transcript().clone();
    let tls_transcript = prover.tls_transcript().clone();
    prover.close().await?;

    let mut att_req_builder = AttestationRequest::builder(&request_config);
    att_req_builder
        .server_name(ServerName::Dns(args.server_name.as_str().try_into()?))
        .handshake_data(HandshakeData {
            certs: tls_transcript
                .server_cert_chain()
                .ok_or_else(|| anyhow::anyhow!("missing server cert chain"))?
                .to_vec(),
            sig: tls_transcript
                .server_signature()
                .ok_or_else(|| anyhow::anyhow!("missing server signature"))?
                .clone(),
            binding: tls_transcript.certificate_binding().clone(),
        })
        .transcript(prover_transcript)
        .transcript_commitments(transcript_secrets, transcript_commitments);

    let (att_request, secrets) = att_req_builder.build(&CryptoProvider::default())?;

    // 5. Reclaim socket and exchange AttestationRequest -> Attestation with notary.
    handle.close();
    let mut socket = driver_task.await??;

    let request_bytes = bincode::serialize(&att_request)?;
    socket.write_all(&request_bytes).await?;
    socket.close().await?;

    let mut attestation_bytes = Vec::new();
    socket.read_to_end(&mut attestation_bytes).await?;
    let attestation: Attestation = bincode::deserialize(&attestation_bytes)?;

    let provider = CryptoProvider::default();
    att_request.validate(&attestation, &provider)?;

    // 6. Build selectively disclosed Presentation:
    //    - Redact all specified request header values (e.g. Authorization)
    //    - Redact entire request body (protects private prompt/messages in ZK)
    //    - Reveal full HTTP response so third parties can verify exact logprobs
    let transcript = HttpTranscript::parse(secrets.transcript())?;
    let mut proof_builder = secrets.transcript_proof_builder();

    let req = &transcript.requests[0];
    proof_builder.reveal_sent(req.without_data())?;
    proof_builder.reveal_sent(&req.request.target)?;
    for header in &req.headers {
        let should_redact = args
            .redact_headers
            .iter()
            .any(|h| header.name.as_str().eq_ignore_ascii_case(h));
        if should_redact {
            proof_builder.reveal_sent(header.without_value())?;
        } else {
            proof_builder.reveal_sent(header)?;
        }
    }
    // Note: req.body is intentionally NOT revealed when redact_json_keys is non-empty
    // (or always redacted for VPP causal prompt privacy).
    let _ = &args.redact_json_keys;

    let resp = &transcript.responses[0];
    proof_builder.reveal_recv(resp)?;

    let transcript_proof = proof_builder.build()?;

    let mut pres_builder = attestation.presentation_builder(&provider);
    pres_builder
        .identity_proof(secrets.identity_proof())
        .transcript_proof(transcript_proof);
    let presentation: Presentation = pres_builder.build()?;

    std::fs::write(&args.output_presentation, bincode::serialize(&presentation)?)?;
    std::fs::write(&args.output_response, &body_bytes)?;

    Ok(())
}
