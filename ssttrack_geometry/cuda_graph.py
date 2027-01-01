"""Optional CUDA graph replay for single-window SSTtrack inference."""

from types import FunctionType, MethodType, SimpleNamespace

import torch


class CachedConstants:
    def __init__(self, device):
        self.values = {value: torch.tensor(value, device=device) for value in
                       ((.485, .456, .406), (.229, .224, .225))}

    def tensor(self, value):
        return self.values[tuple(value)]

    def __getattr__(self, name):
        return getattr(torch, name)


def split_channel(features, order):
    # The original means are returned for inspection and discarded by the backbone.
    indices = order[1][0]
    return [features[None, 0, indices[i:i + 3], :, :] for i in range(0, 15, 3)], None


def normalize(image, mean, std):
    return image.clone().sub_(mean[:, None, None]).div_(std[:, None, None])


class GraphForward:
    def __init__(self, network):
        self.network = network
        self.forward = network.forward
        self.cases = {}
        backbone = network.backbone
        original = backbone.forward_features.__func__
        scope = dict(original.__globals__, torch=CachedConstants(next(network.parameters()).device),
                     split_channel=split_channel, tvisf=SimpleNamespace(normalize=normalize))
        implementation = FunctionType(original.__code__, scope, original.__name__, original.__defaults__)
        self.prepared = MethodType(implementation, backbone)

    def capture(self, template, search, temporal):
        # Warm up the original operators with the same tensor shapes as the captured replay.
        static_template = template.clone()
        static_search = search.clone()
        static_temporal = [value.clone() for value in temporal]
        original = self.network.backbone.forward_features
        self.network.backbone.forward_features = self.prepared
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.forward(template=static_template, search=static_search,
                             training=False, tgt_pre=list(static_temporal))
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.forward(template=static_template, search=static_search,
                                      training=False, tgt_pre=list(static_temporal))
                outputs = {key: result[key] for key in ("score_map", "size_map", "offset_map")}
                newest = result["tgt"][-1]
        finally:
            self.network.backbone.forward_features = original
        return graph, static_template, static_search, static_temporal, outputs, newest

    def __call__(self, *, template, search, training, tgt_pre):
        if training or template.shape[0] != 1 or search.shape[0] != 1:
            raise ValueError("CUDA graph use is restricted to single-window inference.")
        length = len(tgt_pre)
        if length not in self.cases:
            self.cases[length] = self.capture(template, search, tgt_pre)
        graph, static_template, static_search, static_temporal, outputs, newest = self.cases[length]
        static_template.copy_(template)
        static_search.copy_(search)
        for target, source in zip(static_temporal, tgt_pre):
            target.copy_(source)
        graph.replay()
        return dict(**outputs, tgt=[*tgt_pre[-2:], newest.clone()])
