//! Bitstream filter graph API — port of `FFmpeg/libavcodec/bsfgraph.c`,
//! `bsf/source.c`, and `bsf/sink.c` (FFmpeg 9.1 experimental graph API).
//!
//! Models an explicit DAG of packet-processing nodes (`source` → one or more
//! bitstream filters → `sink`) with link validation, topological parameter
//! propagation, FIFO buffering, backpressure (`max_buffered_packets`),
//! `AV_BSF_SOURCE_FLAG_*`, `AV_BSF_SINK_FLAG_*`, and demand-driven
//! `run_once` scheduling.

use std::collections::VecDeque;

use crate::{
    codec::{packet::Packet, params::CodecParameters},
    fferror::{Error, Result},
    util::rational::Rational,
};

use super::BsfContext;

/// Flags for [`BsfGraph::source_add_packet`] (`AV_BSF_SOURCE_FLAG_*`).
pub mod source_flags {
    /// Immediately run the graph until idle after enqueueing.
    pub const PUSH: u32 = 1 << 0;
    /// Keep caller's packet reference (clone instead of moving).
    pub const KEEP_REF: u32 = 1 << 1;
}

/// Flags for [`BsfGraph::sink_get_packet`] (`AV_BSF_SINK_FLAG_*`).
pub mod sink_flags {
    /// Read the next packet without removing it from the sink buffer.
    pub const PEEK: u32 = 1 << 0;
    /// Do not pull/activate upstream filters if no packet is already buffered.
    pub const NO_REQUEST: u32 = 1 << 1;
}

/// Opaque handle to a node inside a [`BsfGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BsfNodeId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LinkId(usize);

struct Link {
    src: BsfNodeId,
    dst: BsfNodeId,
    par: CodecParameters,
    time_base: Rational,
    fifo: VecDeque<Packet>,
    status_in: Option<i32>, // Some(0) = EOF
    status_out: bool,       // downstream stopped accepting
    packet_wanted_out: bool,
    configured: bool,
}

enum NodeKind {
    Source {
        par: CodecParameters,
        time_base: Rational,
        eof: bool,
        last_pts: i64,
        nb_failed_requests: u32,
    },
    Sink {
        peeked_pkt: Option<Packet>,
    },
    Filter {
        ctx: Box<BsfContext>,
        eof_sent: bool,
        eof_reached: bool,
    },
}

struct Node {
    filter_name: String,
    instance_name: String,
    kind: NodeKind,
    inputs: Vec<Option<LinkId>>,
    outputs: Vec<Option<LinkId>>,
    ready: u32,
}

/// `AVBitStreamFilterGraph` (FFmpeg 9.1).
pub struct BsfGraph {
    nodes: Vec<Node>,
    links: Vec<Link>,
    source_nodes: Vec<BsfNodeId>,
    /// Maximum total buffered packets across all links (0 = unlimited).
    pub max_buffered_packets: usize,
    configured: bool,
}

impl Default for BsfGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl BsfGraph {
    /// `av_bsf_graph_alloc`.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            links: Vec::new(),
            source_nodes: Vec::new(),
            max_buffered_packets: 0,
            configured: false,
        }
    }

    /// `av_bsf_graph_create_filter`: instantiate `"source"`, `"sink"`, or any
    /// registered bitstream filter (`"null"`, `"trim"`, `"side_data"`,
    /// `"jpegapp"`, or a `,`-separated chain via `"bsf_list"`).
    pub fn create_filter(
        &mut self,
        filter_name: &str,
        instance_name: Option<&str>,
        args: Option<&str>,
    ) -> Result<BsfNodeId> {
        let inst = instance_name.unwrap_or(filter_name).to_string();
        let (kind, nb_in, nb_out) = match filter_name {
            "source" => {
                let mut tb = Rational::UNKNOWN;
                if let Some(a) = args
                    && !a.trim().is_empty()
                {
                    for pair in a.split(':') {
                        if let Some((k, v)) = pair.split_once('=')
                            && k.trim() == "time_base"
                        {
                            tb = parse_rational(v)?;
                        }
                    }
                }
                (
                    NodeKind::Source {
                        par: CodecParameters::default(),
                        time_base: tb,
                        eof: false,
                        last_pts: 0,
                        nb_failed_requests: 0,
                    },
                    0usize,
                    1usize,
                )
            }
            "sink" => (NodeKind::Sink { peeked_pkt: None }, 1usize, 0usize),
            name => {
                let mut ctx = BsfContext::alloc(name)?;
                if let Some(a) = args
                    && !a.trim().is_empty()
                {
                    ctx.set_options_from_str(a)?;
                }
                (
                    NodeKind::Filter {
                        ctx: Box::new(ctx),
                        eof_sent: false,
                        eof_reached: false,
                    },
                    1usize,
                    1usize,
                )
            }
        };

        let id = BsfNodeId(self.nodes.len());
        self.nodes.push(Node {
            filter_name: filter_name.to_string(),
            instance_name: inst,
            kind,
            inputs: vec![None; nb_in],
            outputs: vec![None; nb_out],
            ready: 0,
        });
        Ok(id)
    }

    /// `av_bsf_graph_get_filter`.
    pub fn get_filter(&self, name: &str) -> Option<BsfNodeId> {
        self.nodes
            .iter()
            .position(|n| n.instance_name == name)
            .map(BsfNodeId)
    }

    /// Number of filter instances in the graph (`graph->nb_filters`).
    pub fn nb_filters(&self) -> usize {
        self.nodes.len()
    }

    /// `av_bsf_source_parameters_set` (plus optional time_base override).
    pub fn source_parameters_set(
        &mut self,
        src: BsfNodeId,
        par: CodecParameters,
        time_base: Option<Rational>,
    ) -> Result<()> {
        let node = self
            .nodes
            .get_mut(src.0)
            .ok_or_else(|| Error::InvalidArgument("invalid source node".into()))?;
        match &mut node.kind {
            NodeKind::Source {
                par: dst_par,
                time_base: dst_tb,
                ..
            } => {
                *dst_par = par;
                if let Some(tb) = time_base {
                    *dst_tb = tb;
                }
                Ok(())
            }
            _ => Err(Error::InvalidArgument("node is not a BSF source".into())),
        }
    }

    /// Attach or replace a `coded_side_data` entry on a `"source"` node before `config()`.
    pub fn source_set_coded_side_data(
        &mut self,
        src: BsfNodeId,
        kind: crate::codec::packet::PacketSideDataType,
        data: Vec<u8>,
    ) -> Result<()> {
        let node = self
            .nodes
            .get_mut(src.0)
            .ok_or_else(|| Error::InvalidArgument("invalid source node".into()))?;
        match &mut node.kind {
            NodeKind::Source { par, .. } => {
                par.set_coded_side_data(kind, data);
                Ok(())
            }
            _ => Err(Error::InvalidArgument("node is not a BSF source".into())),
        }
    }

    /// `av_bsf_link(src, src_pad, dst, dst_pad)`.
    pub fn link(
        &mut self,
        src: BsfNodeId,
        src_pad: usize,
        dst: BsfNodeId,
        dst_pad: usize,
    ) -> Result<()> {
        if src.0 >= self.nodes.len() || dst.0 >= self.nodes.len() {
            return Err(Error::InvalidArgument("node id out of range".into()));
        }
        if src_pad >= self.nodes[src.0].outputs.len() {
            return Err(Error::InvalidArgument(format!(
                "source pad {src_pad} out of range for '{}'",
                self.nodes[src.0].instance_name
            )));
        }
        if dst_pad >= self.nodes[dst.0].inputs.len() {
            return Err(Error::InvalidArgument(format!(
                "destination pad {dst_pad} out of range for '{}'",
                self.nodes[dst.0].instance_name
            )));
        }
        if self.nodes[src.0].outputs[src_pad].is_some()
            || self.nodes[dst.0].inputs[dst_pad].is_some()
        {
            return Err(Error::InvalidArgument("pad already connected".into()));
        }
        let link_id = LinkId(self.links.len());
        self.links.push(Link {
            src,
            dst,
            par: CodecParameters::default(),
            time_base: Rational::UNKNOWN,
            fifo: VecDeque::new(),
            status_in: None,
            status_out: false,
            packet_wanted_out: false,
            configured: false,
        });
        self.nodes[src.0].outputs[src_pad] = Some(link_id);
        self.nodes[dst.0].inputs[dst_pad] = Some(link_id);
        Ok(())
    }

    /// `av_bsf_graph_config`: validate all pads are connected, check for cycles,
    /// and configure links + initialize each BSF from sources to sinks.
    pub fn config(&mut self) -> Result<()> {
        // 1. Validate every input and output pad is connected.
        for node in &self.nodes {
            for (j, inp) in node.inputs.iter().enumerate() {
                if inp.is_none() {
                    return Err(Error::InvalidArgument(format!(
                        "input pad {j} of filter '{}' ({}) not connected",
                        node.instance_name, node.filter_name
                    )));
                }
            }
            for (j, outp) in node.outputs.iter().enumerate() {
                if outp.is_none() {
                    return Err(Error::InvalidArgument(format!(
                        "output pad {j} of filter '{}' ({}) not connected",
                        node.instance_name, node.filter_name
                    )));
                }
            }
        }

        // 2. Collect sources and validate their time_bases.
        self.source_nodes.clear();
        for (i, node) in self.nodes.iter().enumerate() {
            if let NodeKind::Source { time_base, .. } = &node.kind {
                if time_base.num <= 0 || time_base.den <= 0 {
                    return Err(Error::InvalidArgument(format!(
                        "source '{}' has invalid time_base {}/{}",
                        node.instance_name, time_base.num, time_base.den
                    )));
                }
                self.source_nodes.push(BsfNodeId(i));
            }
        }

        // 3. Configure links recursively from every sink (matching graph_config_links).
        let sinks: Vec<BsfNodeId> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.outputs.is_empty())
            .map(|(i, _)| BsfNodeId(i))
            .collect();
        let mut visiting = vec![false; self.links.len()];
        for sink in sinks {
            let in_links: Vec<LinkId> = self.nodes[sink.0]
                .inputs
                .iter()
                .filter_map(|l| *l)
                .collect();
            for lid in in_links {
                self.config_link(lid, &mut visiting)?;
            }
        }

        self.configured = true;
        Ok(())
    }

    fn config_link(&mut self, lid: LinkId, visiting: &mut [bool]) -> Result<()> {
        if self.links[lid.0].configured {
            return Ok(());
        }
        if visiting[lid.0] {
            return Err(Error::InvalidArgument("cycle detected in BSF graph".into()));
        }
        visiting[lid.0] = true;

        let src_id = self.links[lid.0].src;
        // First configure upstream input links of src_id.
        let up_links: Vec<LinkId> = self.nodes[src_id.0]
            .inputs
            .iter()
            .filter_map(|l| *l)
            .collect();
        for ul in up_links {
            self.config_link(ul, visiting)?;
        }

        let first_in = self.nodes[src_id.0].inputs.first().and_then(|l| *l);
        let (par_out, tb_out) = match &mut self.nodes[src_id.0].kind {
            NodeKind::Source { par, time_base, .. } => (par.clone(), *time_base),
            NodeKind::Filter { ctx, .. } => {
                let in_lid = first_in.unwrap();
                ctx.par_in = self.links[in_lid.0].par.clone();
                ctx.time_base_in = self.links[in_lid.0].time_base;
                ctx.init()?;
                (ctx.par_out.clone(), ctx.time_base_out)
            }
            NodeKind::Sink { .. } => unreachable!("sink has no outputs"),
        };

        self.links[lid.0].par = par_out;
        self.links[lid.0].time_base = tb_out;
        self.links[lid.0].configured = true;
        visiting[lid.0] = false;
        Ok(())
    }

    fn total_buffered(&self) -> usize {
        self.links.iter().map(|l| l.fifo.len()).sum()
    }

    /// `av_bsf_source_add_packet`.
    pub fn source_add_packet(
        &mut self,
        src: BsfNodeId,
        pkt: Option<Packet>,
        flags: u32,
    ) -> Result<()> {
        if !self.configured {
            return Err(Error::InvalidArgument("BSF graph not configured".into()));
        }
        let Some(pkt) = pkt.filter(|p| !p.is_empty()) else {
            let last_pts = match &self.nodes[src.0].kind {
                NodeKind::Source { last_pts, .. } => *last_pts,
                _ => return Err(Error::InvalidArgument("node is not a BSF source".into())),
            };
            return self.source_close(src, last_pts, flags);
        };

        let out_lid = self.nodes[src.0]
            .outputs
            .first()
            .and_then(|o| *o)
            .ok_or_else(|| Error::InvalidArgument("source has no output link".into()))?;

        match &mut self.nodes[src.0].kind {
            NodeKind::Source {
                eof,
                last_pts,
                nb_failed_requests,
                ..
            } => {
                *nb_failed_requests = 0;
                if *eof || self.links[out_lid.0].status_out {
                    *eof = true;
                    return Err(Error::Eof);
                }
                *last_pts = pkt.pts.saturating_add(pkt.duration);
            }
            _ => return Err(Error::InvalidArgument("node is not a BSF source".into())),
        }

        if self.max_buffered_packets > 0 && self.total_buffered() >= self.max_buffered_packets {
            return Err(Error::Again);
        }

        self.links[out_lid.0].fifo.push_back(pkt);
        self.links[out_lid.0].packet_wanted_out = false;
        let dst = self.links[out_lid.0].dst;
        self.nodes[dst.0].ready = self.nodes[dst.0].ready.max(300);

        if flags & source_flags::PUSH != 0 {
            loop {
                match self.run_once() {
                    Ok(()) => {}
                    Err(Error::Again) => break,
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// `av_bsf_source_close`.
    pub fn source_close(&mut self, src: BsfNodeId, _pts: i64, flags: u32) -> Result<()> {
        let out_lid = self.nodes[src.0]
            .outputs
            .first()
            .and_then(|o| *o)
            .ok_or_else(|| Error::InvalidArgument("source has no output link".into()))?;
        match &mut self.nodes[src.0].kind {
            NodeKind::Source { eof, .. } => {
                *eof = true;
            }
            _ => return Err(Error::InvalidArgument("node is not a BSF source".into())),
        }
        self.links[out_lid.0].status_in = Some(0);
        let dst = self.links[out_lid.0].dst;
        self.nodes[dst.0].ready = self.nodes[dst.0].ready.max(200);
        if flags & source_flags::PUSH != 0 {
            loop {
                match self.run_once() {
                    Ok(()) => {}
                    Err(Error::Again) => break,
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// `av_bsf_source_get_status` (`Ok(())` or `Err(Error::Eof)`).
    pub fn source_get_status(&self, src: BsfNodeId) -> Result<()> {
        let out_lid = self.nodes[src.0]
            .outputs
            .first()
            .and_then(|o| *o)
            .ok_or_else(|| Error::InvalidArgument("source has no output link".into()))?;
        match &self.nodes[src.0].kind {
            NodeKind::Source { eof, .. } => {
                if *eof || self.links[out_lid.0].status_out {
                    Err(Error::Eof)
                } else {
                    Ok(())
                }
            }
            _ => Err(Error::InvalidArgument("node is not a BSF source".into())),
        }
    }

    /// `av_bsf_graph_source_needs_input`: returns index in `source_nodes` of
    /// the source with the most failed requests, or `Err(Error::Eof)` if all
    /// sources are closed.
    pub fn source_needs_input(&self) -> Result<usize> {
        let mut best: Option<(usize, u32)> = None;
        for (i, &src) in self.source_nodes.iter().enumerate() {
            if self.source_get_status(src).is_err() {
                continue;
            }
            if let NodeKind::Source {
                nb_failed_requests, ..
            } = self.nodes[src.0].kind
            {
                let req = nb_failed_requests;
                if best.is_none_or(|(_, max_req)| req > max_req) {
                    best = Some((i, req));
                }
            }
        }
        best.map(|(idx, _)| idx).ok_or(Error::Eof)
    }

    /// `ff_bsf_graph_run_once`: activate the highest-priority ready filter once.
    pub fn run_once(&mut self) -> Result<()> {
        if self.nodes.is_empty() {
            return Err(Error::Again);
        }
        let mut best_idx = None;
        let mut best_ready = 0u32;
        for (i, node) in self.nodes.iter().enumerate() {
            if node.ready > best_ready {
                best_ready = node.ready;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            return Err(Error::Again);
        };
        self.nodes[idx].ready = 0;
        self.activate_node(BsfNodeId(idx))
    }

    fn activate_node(&mut self, id: BsfNodeId) -> Result<()> {
        let in_lid = self.nodes[id.0].inputs.first().and_then(|l| *l);
        let out_lid = self.nodes[id.0].outputs.first().and_then(|l| *l);

        match &mut self.nodes[id.0].kind {
            NodeKind::Source {
                eof,
                nb_failed_requests,
                ..
            } => {
                let out_lid = out_lid.unwrap();
                if self.links[out_lid.0].status_out {
                    *eof = true;
                    return Ok(());
                }
                if *eof {
                    self.links[out_lid.0].status_in = Some(0);
                    let dst = self.links[out_lid.0].dst;
                    self.nodes[dst.0].ready = self.nodes[dst.0].ready.max(200);
                    return Ok(());
                }
                *nb_failed_requests = nb_failed_requests.saturating_add(1);
                Err(Error::Again)
            }
            NodeKind::Sink { .. } => Ok(()),
            NodeKind::Filter {
                ctx,
                eof_sent,
                eof_reached,
            } => {
                let in_lid = in_lid.unwrap();
                let out_lid = out_lid.unwrap();

                if self.links[out_lid.0].status_out {
                    self.links[in_lid.0].status_out = true;
                    return Ok(());
                }

                // First try draining any output already available from ctx.
                match ctx.receive_packet() {
                    Ok(pkt) => {
                        self.links[out_lid.0].fifo.push_back(pkt);
                        self.links[out_lid.0].packet_wanted_out = false;
                        let dst = self.links[out_lid.0].dst;
                        self.nodes[dst.0].ready = self.nodes[dst.0].ready.max(300);
                        // Stay ready in case more packets can be drained.
                        self.nodes[id.0].ready = self.nodes[id.0].ready.max(200);
                        return Ok(());
                    }
                    Err(Error::Eof) => {
                        *eof_reached = true;
                        self.links[out_lid.0].status_in = Some(0);
                        self.links[in_lid.0].status_out = true;
                        let dst = self.links[out_lid.0].dst;
                        self.nodes[dst.0].ready = self.nodes[dst.0].ready.max(200);
                        return Ok(());
                    }
                    Err(Error::Again) => {}
                    Err(e) => return Err(e),
                }

                // Feed one packet (or EOF) from the input link if available.
                if let Some(pkt) = self.links[in_lid.0].fifo.pop_front() {
                    ctx.send_packet(Some(pkt))?;
                    self.nodes[id.0].ready = self.nodes[id.0].ready.max(300);
                    return Ok(());
                }
                if self.links[in_lid.0].status_in.is_some() && !*eof_sent {
                    ctx.send_packet(None)?;
                    *eof_sent = true;
                    self.nodes[id.0].ready = self.nodes[id.0].ready.max(250);
                    return Ok(());
                }

                // Downstream wants a packet: propagate request upstream.
                if self.links[out_lid.0].packet_wanted_out && !*eof_reached {
                    self.links[in_lid.0].packet_wanted_out = true;
                    let src = self.links[in_lid.0].src;
                    self.nodes[src.0].ready = self.nodes[src.0].ready.max(100);
                }
                Ok(())
            }
        }
    }

    /// `av_bsf_sink_get_packet`.
    pub fn sink_get_packet(&mut self, sink: BsfNodeId, flags: u32) -> Result<Packet> {
        if !self.configured {
            return Err(Error::InvalidArgument("BSF graph not configured".into()));
        }
        let in_lid = self.nodes[sink.0]
            .inputs
            .first()
            .and_then(|l| *l)
            .ok_or_else(|| Error::InvalidArgument("sink has no input link".into()))?;

        // Serve previously peeked packet if present.
        if let NodeKind::Sink { peeked_pkt } = &mut self.nodes[sink.0].kind {
            if let Some(pkt) = peeked_pkt.take() {
                if flags & sink_flags::PEEK != 0 {
                    let cloned = pkt.clone();
                    *peeked_pkt = Some(pkt);
                    return Ok(cloned);
                }
                return Ok(pkt);
            }
        } else {
            return Err(Error::InvalidArgument("node is not a BSF sink".into()));
        }

        loop {
            if let Some(pkt) = self.links[in_lid.0].fifo.pop_front() {
                if flags & sink_flags::PEEK != 0 {
                    let cloned = pkt.clone();
                    if let NodeKind::Sink { peeked_pkt } = &mut self.nodes[sink.0].kind {
                        *peeked_pkt = Some(pkt);
                    }
                    return Ok(cloned);
                }
                return Ok(pkt);
            }
            if self.links[in_lid.0].status_in.is_some() {
                return Err(Error::Eof);
            }
            if flags & sink_flags::NO_REQUEST != 0 {
                return Err(Error::Again);
            }

            if !self.links[in_lid.0].packet_wanted_out {
                self.links[in_lid.0].packet_wanted_out = true;
                let src = self.links[in_lid.0].src;
                self.nodes[src.0].ready = self.nodes[src.0].ready.max(100);
            }

            match self.run_once() {
                Ok(()) => {}
                Err(Error::Again) => {
                    // Nothing left ready and no packet arrived -> caller must feed source.
                    if self.links[in_lid.0].fifo.is_empty()
                        && self.links[in_lid.0].status_in.is_none()
                    {
                        return Err(Error::Again);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// `av_bsf_sink_get_time_base`.
    pub fn sink_get_time_base(&self, sink: BsfNodeId) -> Result<Rational> {
        let in_lid = self.nodes[sink.0]
            .inputs
            .first()
            .and_then(|l| *l)
            .ok_or_else(|| Error::InvalidArgument("sink has no input link".into()))?;
        if !matches!(self.nodes[sink.0].kind, NodeKind::Sink { .. }) {
            return Err(Error::InvalidArgument("node is not a BSF sink".into()));
        }
        Ok(self.links[in_lid.0].time_base)
    }

    /// `av_bsf_sink_get_parameters`.
    pub fn sink_get_parameters(&self, sink: BsfNodeId) -> Result<&CodecParameters> {
        let in_lid = self.nodes[sink.0]
            .inputs
            .first()
            .and_then(|l| *l)
            .ok_or_else(|| Error::InvalidArgument("sink has no input link".into()))?;
        if !matches!(self.nodes[sink.0].kind, NodeKind::Sink { .. }) {
            return Err(Error::InvalidArgument("node is not a BSF sink".into()));
        }
        Ok(&self.links[in_lid.0].par)
    }
}

fn parse_rational(s: &str) -> Result<Rational> {
    let s = s.trim();
    if let Some((a, b)) = s.split_once('/') {
        let num: i32 = a
            .trim()
            .parse()
            .map_err(|_| Error::InvalidArgument(format!("invalid rational '{s}'")))?;
        let den: i32 = b
            .trim()
            .parse()
            .map_err(|_| Error::InvalidArgument(format!("invalid rational '{s}'")))?;
        if den <= 0 {
            return Err(Error::InvalidArgument(format!("invalid rational '{s}'")));
        }
        Ok(Rational::new(num, den))
    } else {
        let num: i32 = s
            .parse()
            .map_err(|_| Error::InvalidArgument(format!("invalid rational '{s}'")))?;
        Ok(Rational::new(num, 1))
    }
}
