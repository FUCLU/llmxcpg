"""CPU/model checks for the optional Q chunking runtime."""
import contextlib
import copy
import io
import unittest

from reproduction.runtime_models import generate_with_chunked_prefill





class QMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cls.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(17)
        config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=1024, bos_token_id=1, eos_token_id=63,
                             pad_token_id=0, attn_implementation="eager")
        cls.model = Qwen2ForCausalLM(config).eval().to("cpu")

    def test_complete_prompts_crossing_chunk_boundary_match_full_prefill(self):
        torch = self.torch
        for length in (1, 31, 513, 529):
            inputs = {"input_ids": torch.randint(2, 55, (1, length))}
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            config = copy.deepcopy(self.model.generation_config)
            config.max_length = None
            config.max_new_tokens = 5
            config.do_sample = False
            config.pad_token_id = 63
            with torch.inference_mode():
                baseline = self.model.generate(**inputs, generation_config=config, logits_to_keep=1)
            calls = []
            hook = self.model.register_forward_pre_hook(
                lambda model, args, kwargs: calls.append(kwargs["input_ids"].shape[1]), with_kwargs=True)
            try:
                output, info = generate_with_chunked_prefill(self.model, inputs, 5, 63, torch)
            finally:
                hook.remove()
            self.assertTrue(torch.equal(output, baseline), f"Different tokens for complete {length}-token prompt")
            self.assertTrue(torch.equal(output[:, :length], inputs["input_ids"]))
            self.assertLessEqual(max(calls), 512)
            self.assertFalse(info["input_truncated"])

    def test_oom_retries_with_smaller_chunk_without_altering_input(self):
        from transformers import GenerationConfig
        torch = self.torch
        inputs = {"input_ids": torch.tensor([[1, 2]])}
        seen = []

        class FakeOOMModel:
            generation_config = GenerationConfig()

            def generate(self, **kwargs):
                seen.append(kwargs["generation_config"].prefill_chunk_size)
                if len(seen) == 1:
                    raise torch.cuda.OutOfMemoryError("fixture OOM; no GPU allocation")
                return torch.tensor([[1, 2, 3]])

        with contextlib.redirect_stdout(io.StringIO()):
            output, info = generate_with_chunked_prefill(FakeOOMModel(), inputs, 7, 63, torch)
        self.assertEqual(seen, [512, 128])
        self.assertEqual(info["prefill_chunk_size"], 128)
        self.assertEqual(len(info["oom_retries"]), 1)
        self.assertEqual(inputs["input_ids"].tolist(), [[1, 2]])
        self.assertEqual(output.tolist(), [[1, 2, 3]])

    def test_all_oom_attempts_are_reported(self):
        from transformers import GenerationConfig
        torch = self.torch

        class FakeOOMModel:
            generation_config = GenerationConfig()

            def generate(self, **kwargs):
                raise torch.cuda.OutOfMemoryError("fixture OOM; no GPU allocation")

        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(torch.cuda.OutOfMemoryError):
            generate_with_chunked_prefill(FakeOOMModel(), {"input_ids": torch.tensor([[1, 2]])}, 7, 63, torch)




if __name__ == "__main__":
    unittest.main()
