use std::path::Path;

use anyhow::{Context, Result, bail};
use tlsn::webpki::{CertificateDer, RootCertStore};

#[derive(Debug, Clone)]
pub struct ParsedHttpsUrl {
    pub host: String,
    pub port: u16,
    pub path_and_query: String,
}

pub fn parse_https_url(raw: &str) -> Result<ParsedHttpsUrl> {
    let rest = raw
        .strip_prefix("https://")
        .ok_or_else(|| anyhow::anyhow!("URL must start with https:// (got {raw})"))?;

    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, "/".to_string()),
    };

    if authority.is_empty() {
        bail!("URL missing host: {raw}");
    }

    let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
        let port: u16 = p
            .parse()
            .with_context(|| format!("invalid port in URL: {raw}"))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), 443)
    };

    Ok(ParsedHttpsUrl {
        host,
        port,
        path_and_query,
    })
}

pub fn parse_notary_addr(raw: &str) -> String {
    let stripped = raw
        .strip_prefix("tcp://")
        .or_else(|| raw.strip_prefix("http://"))
        .or_else(|| raw.strip_prefix("https://"))
        .unwrap_or(raw);
    stripped.split('/').next().unwrap_or(stripped).to_string()
}

pub fn load_root_store(ca_cert_der: Option<&Path>) -> Result<RootCertStore> {
    if let Some(path) = ca_cert_der {
        let der = std::fs::read(path)
            .with_context(|| format!("failed reading CA cert DER at {}", path.display()))?;
        Ok(RootCertStore {
            roots: vec![CertificateDer(der)],
        })
    } else {
        Ok(RootCertStore::mozilla())
    }
}
