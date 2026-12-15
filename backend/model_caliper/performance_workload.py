"""Prepare replayable chat inputs for an independent performance test."""

from hashlib import sha256
from itertools import cycle, islice
from json import dumps, loads
from pathlib import Path
from random import Random

from .evalscope_bridge import require_evalscope
from .test_config import PERFORMANCE_HUB_DATASETS, PerformancePlan

Chat = list[dict[str, str]]
MATERIALS = Path(__file__).with_name("workloads")
NATURAL_PROMPTS = {"real40_en": "real40-en-v1.json", "chinese32": "chinese32-v1.json"}


def prompt_digest(inputs: list[Chat]) -> str:
    return sha256(
        dumps(inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def local_tokenizer(path: str):
    from transformers import AutoTokenizer

    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError("The tokenizer directory does not exist on the ModelCaliper server.")
    return AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


def dataset_messages(settings: PerformancePlan):
    from evalscope.api.dataset.hub import load_dataset_from_hub
    from evalscope.perf.arguments import Arguments
    from evalscope.perf.plugin.datasets import LongAlpacaDatasetPlugin
    from evalscope.perf.plugin.registry import DatasetRegistry

    class DataOnlyLongAlpaca(LongAlpacaDatasetPlugin):
        def load_hub_dataset(self, dataset_id=None, split="train", subset="default"):
            source = self.dataset_source
            hub = self.query_parameters.data_source
            return load_dataset_from_hub(
                source.resolve_dataset_id(hub),
                split=split,
                subset=subset,
                data_source=hub,
                version=source.resolve_revision(hub),
                trust_remote=False,
            )

    plugin = (
        DataOnlyLongAlpaca
        if settings.dataset == "longalpaca"
        else DatasetRegistry.get_class(settings.dataset)
    )
    args = Arguments(
        model="modelcaliper",
        url="http://127.0.0.1/v1/chat/completions",
        number=1,
        dataset=settings.dataset,
        data_source=settings.dataset_hub,
        apply_chat_template=True,
    )
    return plugin(args).build_messages()


def random_messages(settings: PerformancePlan, tokenizer):
    from evalscope.perf.plugin.datasets.utils import converge_to_token_len

    rng = Random(settings.seed)
    low = settings.min_prompt_length
    high = settings.max_prompt_length
    low = low if low is not None else min(128, high or 512)
    high = high if high is not None else max(low, 512)
    low = max(1, low)
    excluded = set(tokenizer.all_special_ids)
    vocabulary = sorted(
        {
            index
            for token, index in tokenizer.get_vocab().items()
            if index not in excluded and not token.startswith("<0x")
        }
    )
    if not vocabulary:
        raise ValueError("The tokenizer has no usable text tokens.")

    def draw(size: int) -> list[int]:
        return rng.choices(vocabulary, k=size)

    while True:
        size = rng.randint(low, high)
        text, encoded, _ = converge_to_token_len(tokenizer, draw(size), size, draw)
        if not text.strip() or not low <= len(encoded) <= high:
            raise ValueError("The tokenizer could not generate text in the requested token range.")
        yield [{"role": "user", "content": text}]


def reference_prompt(index: int, content: str) -> Chat:
    prefix = f"测试编号 {index:04d}\n请根据材料持续列出部署检查事项，每行一项，避免复述同一句话。\n材料开始\n"
    return [{"role": "user", "content": prefix + content + "\n材料结束"}]


def estimated_reference_messages(target: int, count: int, warmup_tokens: int | None = None) -> list[Chat]:
    # Start with one character per token for the Chinese corpus. Bound the correction for inconsistent usage.
    characters = target
    if warmup_tokens and warmup_tokens > 0:
        characters = round(target * min(4.0, max(0.25, target / warmup_tokens)))
    body_length = max(1, characters - len(reference_prompt(0, "")[0]["content"]))
    corpus = (MATERIALS / "reference-corpus-v2.txt").read_text(encoding="utf-8").rstrip("\n") + "\n"
    body = (corpus * (body_length // len(corpus) + 1))[:body_length]
    return [reference_prompt(index, body) for index in range(count)]


def reference_messages(settings: PerformancePlan, count: int) -> list[Chat]:
    from evalscope.perf.plugin.datasets.utils import tokenize_chat_messages

    assert settings.max_prompt_length is not None and settings.tokenizer_path is not None
    target = settings.max_prompt_length
    tokenizer = local_tokenizer(settings.tokenizer_path)
    corpus = (MATERIALS / "reference-corpus-v2.txt").read_text(encoding="utf-8").rstrip("\n") + "\n"
    tokens = tokenizer.encode(corpus * 256, add_special_tokens=False)
    maximum = min(len(tokens), 4 * target + 4096)
    prompts = []
    for index in range(count):

        def candidate(length: int) -> tuple[int, Chat]:
            content = tokenizer.decode(
                tokens[:length], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            messages = reference_prompt(index, content)
            return len(tokenize_chat_messages(tokenizer, messages)), messages

        low, high = 0, maximum
        while low < high:
            middle = (low + high + 1) // 2
            if candidate(middle)[0] <= target:
                low = middle
            else:
                high = middle - 1
        best_length = -1
        best_messages = None
        for length in range(max(0, low - 32), min(maximum, low + 32) + 1):
            actual, messages = candidate(length)
            if target - 16 <= actual <= target and actual > best_length:
                best_length, best_messages = actual, messages
        if best_messages is None:
            raise ValueError(
                f"Could not fit reference prompt {index} to {target} input tokens with this tokenizer."
            )
        prompts.append(best_messages)
    return prompts


def prepare_load_inputs(settings: PerformancePlan) -> list[Chat]:
    count = max(settings.request_counts()) + max(settings.warmup_counts())
    if settings.dataset == "fixed":
        candidates = ([{"role": "user", "content": settings.prompt or ""}],)
    elif settings.dataset == "line_by_line":
        candidates = (
            [{"role": "user", "content": line.strip()}]
            for line in (settings.prompt or "").splitlines()
            if line.strip()
        )
    elif settings.dataset in NATURAL_PROMPTS:
        document = loads((MATERIALS / NATURAL_PROMPTS[settings.dataset]).read_text(encoding="utf-8"))
        candidates = ([{"role": "user", "content": row["prompt"]}] for row in document["prompts"])
    elif settings.dataset == "reference_corpus":
        if not settings.tokenizer_path:
            assert settings.max_prompt_length is not None
            return estimated_reference_messages(settings.max_prompt_length, count)
        require_evalscope()
        return reference_messages(settings, count)
    elif settings.dataset == "random":
        require_evalscope()
        assert settings.tokenizer_path is not None
        return list(islice(random_messages(settings, local_tokenizer(settings.tokenizer_path)), count))
    else:
        assert settings.dataset in PERFORMANCE_HUB_DATASETS
        require_evalscope()
        candidates = dataset_messages(settings)

    minimum = settings.min_prompt_length or 0
    maximum = settings.max_prompt_length
    tokenizer = (
        local_tokenizer(settings.tokenizer_path) if settings.tokenizer_path and (minimum or maximum) else None
    )

    def wanted(messages: Chat) -> bool:
        if not minimum and maximum is None:
            return True
        length = sum(
            len(tokenizer.encode(message["content"], add_special_tokens=False))
            if tokenizer
            else len(message["content"])
            for message in messages
        )
        return length >= minimum and (maximum is None or length <= maximum)

    pool = list(islice((messages for messages in candidates if messages and wanted(messages)), count))
    if not pool:
        raise ValueError("No performance prompts match the selected input length range.")
    return list(islice(cycle(pool), count))
