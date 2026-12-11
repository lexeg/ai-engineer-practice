"""Unit-тесты пайплайна (unittest, без сети и без скачанных моделей).

Запуск: ``python -m unittest discover -s tests -v`` из корня проекта.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from filmoskop_rag import chunking, data, evaluation, generation, judge, llm, retrieval
from filmoskop_rag.chunking import Chunk
from filmoskop_rag.index import SearchHit, VectorIndex
from filmoskop_rag.retrieval import BM25, rrf_fuse


class CleaningTests(unittest.TestCase):
    """Очистка: кодировки, разметка, переносы, повторы."""

    def test_latin1_mojibake_is_reversed(self) -> None:
        broken = "Объёмный звук".encode("utf-8").decode("latin-1")
        self.assertIn("Объёмный", data.demojibake(broken))

    def test_cp1251_mojibake_is_reversed(self) -> None:
        broken = "Объёмный звук".encode("utf-8").decode("cp1251")
        self.assertIn("Объёмный", data.demojibake(broken))

    def test_html_boilerplate_removed(self) -> None:
        raw = (
            '<html><body><nav class="main-menu">Главная Справка</nav>'
            '<div class="cookie-banner">Мы используем cookie</div>'
            "<article><h1>Ошибка P-107</h1><p>Перезапустите приложение.</p></article>"
            '<aside class="kb-related">Читайте также</aside></body></html>'
        )
        text, flags = data.clean_document(raw, "html")
        self.assertTrue(flags.get("html_stripped"))
        self.assertIn("Перезапустите приложение", text)
        self.assertNotIn("Главная", text)
        self.assertNotIn("cookie", text)
        self.assertNotIn("Читайте также", text)

    def test_markdown_stripped(self) -> None:
        text, _ = data.clean_document("# Заголовок\n\n**Жирный** текст и [ссылка](http://x).", "markdown")
        self.assertIn("Жирный текст и ссылка", text)
        self.assertNotIn("#", text)

    def test_hyphen_breaks_glued(self) -> None:
        text, flags = data.clean_document("Период выбирается при оформ-\nлении подписки.", "text")
        self.assertIn("оформлении", text)
        self.assertTrue(flags.get("hyphen_breaks_fixed"))

    def test_repeated_paragraphs_removed(self) -> None:
        paragraph = "Ошибка P-101 появляется, когда приложению не удаётся соединиться с серверами."
        text, _ = data.clean_document(f"{paragraph}\n\n{paragraph}", "text")
        self.assertEqual(text.count("Ошибка P-101"), 1)

    def test_nbsp_and_dashes_normalized(self) -> None:
        text, _ = data.clean_document("аккаунт,\u00a0профили – и\u00a0ещё", "text")
        self.assertNotIn("\u00a0", text)
        self.assertIn("—", text)


class ChunkingTests(unittest.TestCase):
    """Чанкинг: границы, размеры, перекрытие."""

    def _fake_encode(self, text: str):
        return text.split()

    @staticmethod
    def _fake_decode(tokens):
        return " ".join(tokens)

    def test_fixed_size_windows(self) -> None:
        text = " ".join(f"слово{i}" for i in range(100))
        with patch.object(chunking, "encode", self._fake_encode), patch.object(chunking, "decode", self._fake_decode), patch.object(chunking, "count_tokens", lambda t: len(t.split())):
            chunks = chunking.fixed_size_chunks(text, size=40, overlap=10)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c.split()) <= 40 for c in chunks))

    def test_sentence_chunks_do_not_split_sentences(self) -> None:
        text = " ".join(f"Предложение номер {i} заканчивается точкой." for i in range(20))
        with patch.object(chunking, "count_tokens", lambda t: len(t.split())):
            chunks = chunking.sentence_chunks(text, max_tokens=30, overlap_sentences=1)
        for chunk in chunks:
            self.assertTrue(chunk.rstrip().endswith("."), chunk)

    def test_title_prepended(self) -> None:
        doc = data.Document(doc_id=1, title="Отмена подписки", category="Подписка и оплата", format="text", raw="", text="Отменить подписку можно в настройках.")
        with patch.object(chunking, "count_tokens", lambda t: len(t.split())):
            chunks = chunking.chunk_document(doc, "sentence", 512, 50)
        self.assertTrue(chunks[0].text.startswith("Отмена подписки"))


class DedupTests(unittest.TestCase):
    """Дубли: гомоглифы, почти-совпадения и сохранение уникальных фактов."""

    @staticmethod
    def _doc(doc_id: int, text: str) -> data.Document:
        return data.Document(doc_id, f"t{doc_id}", "c", "text", text, text)

    def test_homoglyph_duplicate_is_grouped(self) -> None:
        cyrillic = "Ошибка P-102 появляется когда число одновременных просмотров превышает лимит тарифа"
        latin = "Ошибкa P-102 пoявляется кoгда числo oднoвременных прoсмотрoв превышает лимит тарифа"
        groups = data.find_duplicate_groups([self._doc(1, cyrillic), self._doc(2, latin)])
        self.assertEqual(groups[1], groups[2])

    def test_near_duplicate_devices_is_grouped(self) -> None:
        body = (
            "Телевизоры Samsung Tizen модели с 2018 года, LG webOS 4.0 и новее, "
            "телевизоры и приставки на Android TV 9 и новее. Приставки Apple TV tvOS 15 и новее. "
            "Телефоны и планшеты iOS 15 и новее, Android 9 и новее. Игровые консоли PlayStation 5 и Xbox Series. "
            "На устройствах вне списка работа приложения не гарантируется. Если устройство не указано, поддержка не гарантируется."
        )
        left = "Поддерживаемые устройства. " + body
        right = "На каких устройствах работает сервис. " + body
        groups = data.find_duplicate_groups([self._doc(1, left), self._doc(2, right)])
        self.assertEqual(groups[1], groups[2])

    def test_unrelated_docs_are_not_grouped(self) -> None:
        left = "Ошибка P-102 означает превышение лимита одновременных просмотров на аккаунте."
        right = "Скачивание фильмов доступно на телефонах и планшетах до двадцати загрузок."
        groups = data.find_duplicate_groups([self._doc(1, left), self._doc(2, right)])
        self.assertNotEqual(groups[1], groups[2])

    def test_merge_keeps_unique_sentences(self) -> None:
        canonical = self._doc(1, "Общий факт один. Уникальный факт канона.")
        duplicate = self._doc(2, "Общий факт один. Уникальный факт дубля.")
        data._merge_alias_texts([canonical, duplicate], {1: 1, 2: 1})
        self.assertIn("Уникальный факт канона", canonical.text)
        self.assertIn("Уникальный факт дубля", canonical.text)
        self.assertEqual(duplicate.flags.get("merged_into"), 1)

    def test_merge_summary_counts_unique_sentences(self) -> None:
        canonical = self._doc(1, "Общий факт один. Уникальный факт канона.")
        duplicate = self._doc(2, "Общий факт один. Уникальный факт дубля.")
        data._merge_alias_texts([canonical, duplicate], {1: 1, 2: 1})
        summary = data.alias_groups_summary([canonical, duplicate])
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["merged_sentences"], 3)
        for member in summary[0]["members"]:
            self.assertEqual(member["unique_sentences"], 1)
            self.assertEqual(member["kept"], member["sentences"])


class MetricsTests(unittest.TestCase):
    """Метрики: формулы, верхние границы, alias-группы."""

    def test_precision_recall_mrr(self) -> None:
        with patch("filmoskop_rag.evaluation.config", evaluation.config):
            result = retrieval.RetrievalResult(
                query="q",
                hits=[
                    SearchHit(Chunk("1:0", 1, "a", "c", "t", 10, "s", 0, 1), 0.9, 0),
                    SearchHit(Chunk("2:0", 2, "b", "c", "t", 10, "s", 0, 2), 0.8, 1),
                ],
                mode="dense",
            )
            row = evaluation.retrieval_row(result, {"query": "q", "kind": "semantic", "relevant_docs": [2]}, {}, k=5)
        self.assertAlmostEqual(row["recall@5"], 1.0)
        self.assertAlmostEqual(row["precision@5"], 0.2)
        self.assertAlmostEqual(row["rr"], 0.5)

    def test_precision_uses_k_when_fewer_results(self) -> None:
        result = retrieval.RetrievalResult(
            query="q",
            hits=[SearchHit(Chunk("1:0", 1, "a", "c", "t", 10, "s", 0, 1), 0.9, 0)],
            mode="dense",
        )
        row = evaluation.retrieval_row(result, {"query": "q", "kind": "semantic", "relevant_docs": [1]}, {}, k=5)
        self.assertAlmostEqual(row["precision@5"], 0.2)

    def test_precision_empty_result_is_zero(self) -> None:
        result = retrieval.RetrievalResult(query="q", hits=[], mode="dense")
        row = evaluation.retrieval_row(result, {"query": "q", "kind": "semantic", "relevant_docs": [1]}, {}, k=5)
        self.assertEqual(row["precision@5"], 0.0)

    def test_alias_group_counts_once(self) -> None:
        result = retrieval.RetrievalResult(
            query="q",
            hits=[SearchHit(Chunk("77:0", 77, "t", "c", "t", 10, "s", 0, 77), 0.9, 0)],
            mode="dense",
        )
        row = evaluation.retrieval_row(result, {"query": "q", "kind": "semantic", "relevant_docs": [175]}, {175: 77, 77: 77})
        self.assertEqual(row["recall@5"], 1.0)

    def test_ceiling(self) -> None:
        result = retrieval.RetrievalResult(
            query="q",
            hits=[SearchHit(Chunk(f"{i}:0", i, "t", "c", "t", 10, "s", 0, i), 0.9, i) for i in range(5)],
            mode="dense",
        )
        row = evaluation.retrieval_row(result, {"query": "q", "kind": "multi", "relevant_docs": [9, 10]}, {})
        self.assertAlmostEqual(row["precision_ceiling"], 2 / 5)

    def test_bootstrap_ci_direction(self) -> None:
        before = [0.0] * 20
        after = [1.0] * 20
        ci = evaluation.bootstrap_ci(before, after, n_boot=500)
        self.assertEqual(ci["mean_delta"], 1.0)
        self.assertTrue(ci["significant"])


class RetrievalTests(unittest.TestCase):
    """Поиск: RRF, дедупликация, порог, BM25."""

    def setUp(self) -> None:
        self.chunks = [
            Chunk("0:0", 0, "Ошибка P-102", "Ошибки", "Ошибка P-102 превышен лимит просмотров.", 8, "s", 0, 0),
            Chunk("1:0", 1, "Тарифы", "Подписка", "Тариф Стандарт стоит 299 рублей.", 8, "s", 0, 1),
            Chunk("2:0", 2, "Отмена", "Подписка", "Отменить подписку можно в настройках.", 8, "s", 0, 2),
        ]

    def test_rrf_prefers_items_found_by_both(self) -> None:
        fused = rrf_fuse([[1, 2, 3], [2, 3, 1]], k=60, top_k=3)
        self.assertEqual(len(fused), 3)
        self.assertIn(2, fused)

    def test_bm25_finds_exact_code(self) -> None:
        bm25 = BM25(self.chunks)
        hits = bm25.search("ошибка P-102", k=2)
        self.assertTrue(hits)
        self.assertIn("P-102", hits[0].chunk.text)

    def test_threshold_filters(self) -> None:
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
        index = VectorIndex(self.chunks[:2], vectors)

        class FixedEmbedder:
            name = "fixed"
            dim = 2

            def encode_queries(self, texts):
                return np.array([[1.0, 0.0]], dtype="float32")

        retriever = retrieval.Retriever(index=index, embedder=FixedEmbedder())
        hits = retriever.retrieve("q", k=5, mode="dense", threshold=0.5).hits
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.doc_id, 0)

    def test_dedupe_by_doc(self) -> None:
        chunks = [
            Chunk("0:0", 0, "a", "c", "t", 5, "s", 0, 0),
            Chunk("0:1", 0, "a", "c", "t", 5, "s", 1, 0),
            Chunk("1:0", 1, "b", "c", "t", 5, "s", 0, 1),
        ]
        hits = [SearchHit(c, 0.9 - i * 0.1, i) for i, c in enumerate(chunks)]
        unique = retrieval._dedupe_by_doc(hits)
        self.assertEqual([hit.chunk.doc_id for hit in unique], [0, 1])

    def test_dedupe_by_alias_group(self) -> None:
        chunks = [
            Chunk("105:0", 105, "a", "c", "t", 5, "s", 0, 105),
            Chunk("158:0", 158, "b", "c", "t", 5, "s", 0, 105),
            Chunk("1:0", 1, "c", "c", "t", 5, "s", 0, 1),
        ]
        hits = [SearchHit(c, 0.9 - i * 0.1, i) for i, c in enumerate(chunks)]
        unique = retrieval._dedupe_by_doc(hits)
        self.assertEqual([hit.chunk.doc_id for hit in unique], [105, 1])


class GenerationTests(unittest.TestCase):
    """Генерация, распознавание отказа и заглушка StubLLM."""

    def test_stub_answers_from_context(self) -> None:
        stub = llm.StubLLM()
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "Фрагменты базы знаний:\n[1] Ошибка P-102 означает превышение лимита одновременных просмотров.\n\nВопрос: что означает ошибка P-102"},
        ]
        answer = stub.complete(messages)
        self.assertIn("P-102", answer)

    def test_stub_refuses_without_context(self) -> None:
        stub = llm.StubLLM()
        messages = [{"role": "user", "content": "Фрагменты базы знаний:\n[1] Тарифы и цены.\n\nВопрос: есть ли подарочные сертификаты"}]
        self.assertTrue(generation.is_refusal(stub.complete(messages)))

    def test_is_refusal(self) -> None:
        self.assertTrue(generation.is_refusal("В базе знаний ответа нет"))
        self.assertFalse(generation.is_refusal("Ошибка P-102 означает лимит просмотров"))

    def test_refusal_phrase_variants(self) -> None:
        self.assertTrue(generation.is_refusal("В базе знаний ответа нет."))
        self.assertTrue(generation.is_refusal("«в базе знаний ответа нет»"))
        self.assertEqual(generation.refusal_kind("В базе знаний ответа нет. Но есть похожий раздел."), generation.SOFT_REFUSAL)

    def test_tariff_answer_is_not_refusal(self) -> None:
        # Содержательный ответ с «не указано» внутри сравнения — это ответ, а не отказ.
        answer = (
            "Разница между тарифами «Стандарт» и «Максимум»:\n"
            "*   **Звук:** «Максимум» включает звук 5.1 (в «Стандарте» не указано).\n"
            "Текущий тариф действует до конца оплаченного периода."
        )
        self.assertFalse(generation.is_refusal(answer))
        self.assertEqual(generation.refusal_kind(answer), generation.ANSWER)

    def test_student_discount_is_soft_refusal(self) -> None:
        # Отказ своими словами: по смыслу отказ, но не согласованная фраза.
        answer = (
            "Скидка для студентов не упоминается в предоставленных фрагментах. "
            "В разделе «Акции и специальные предложения» говорится, что сервис проводит акции."
        )
        self.assertFalse(generation.is_refusal(answer))
        self.assertEqual(generation.refusal_kind(answer), generation.SOFT_REFUSAL)

    def test_looks_truncated(self) -> None:
        self.assertTrue(generation.looks_truncated("Текущий тариф действует до конца периода, а новый включится"))
        self.assertFalse(generation.looks_truncated("Ответ закончен."))
        self.assertFalse(generation.looks_truncated("*   **Пункт списка.**"))
        self.assertFalse(generation.looks_truncated("В базе знаний ответа нет"))

    def test_generator_passes_max_tokens_and_marks_truncation(self) -> None:
        class FakeRetriever:
            def retrieve(self, query, k, mode, threshold):
                hit = SearchHit(Chunk("1:0", 1, "Тарифы", "c", "Тариф Стандарт стоит 299 рублей.", 8, "s", 0, 1), 0.9, 0)
                return retrieval.RetrievalResult(query=query, hits=[hit], mode=mode)

        class FakeLLM:
            name, mode, last_finish_reason = "fake", "api", None

            def complete(self, messages, temperature=0.0, max_tokens=200, response_format=None):
                self.max_tokens = max_tokens
                self.last_finish_reason = "length"
                return "Тариф Стандарт стоит"

        fake = FakeLLM()
        answer = generation.GroundedGenerator(FakeRetriever(), fake).answer("сколько стоит Стандарт", max_tokens=512)
        self.assertEqual(fake.max_tokens, 512)
        self.assertTrue(answer.truncated)
        self.assertEqual(answer.refusal_kind, generation.ANSWER)

    def test_prompt_context_follows_prompt_order(self) -> None:
        answer = generation.Answer(query="q", text="t", refused=False, context_texts=["a", "b", "c", "d", "e"])
        context = answer.prompt_context
        self.assertEqual([item["n"] for item in context], [1, 2, 3, 4, 5])
        self.assertEqual([item["rank"] for item in context], [1, 3, 5, 4, 2])
        self.assertEqual([item["text"] for item in context], ["a", "c", "e", "d", "b"])

    def test_stub_reports_finish_reason(self) -> None:
        stub = llm.StubLLM()
        stub.complete([{"role": "user", "content": "Фрагменты базы знаний:\n[1] Тарифы.\n\nВопрос: q"}])
        self.assertEqual(stub.last_finish_reason, "stop")


class AnswerProfileTests(unittest.TestCase):
    """Профиль генерации: виды отказов, обрывы, полный контекст в строках."""

    @staticmethod
    def _answer(text: str, truncated: bool = False) -> generation.Answer:
        return generation.Answer(
            query="q",
            text=text,
            refused=generation.is_refusal(text),
            context_texts=["фрагмент"],
            refusal_kind=generation.refusal_kind(text),
            truncated=truncated,
        )

    def test_profile_counts_refusal_kinds_and_truncation(self) -> None:
        answers = [
            self._answer("В базе знаний ответа нет"),
            self._answer("Скидка для студентов не упоминается в предоставленных фрагментах."),
            self._answer("Нет, семейного тарифа нет."),
            self._answer("Тариф Стандарт стоит", truncated=True),
        ]
        queries = [
            {"query": "q1", "kind": "gap", "gold": "отказ", "relevant_docs": []},
            {"query": "q2", "kind": "gap", "gold": "отказ", "relevant_docs": []},
            {"query": "q3", "kind": "gap", "gold": "отказ", "relevant_docs": []},
            {"query": "q4", "kind": "exact", "gold": "299 рублей", "relevant_docs": [1]},
        ]
        profile = evaluation.evaluate_answers(answers, queries, judge.StubJudge())
        overall = profile["overall"]
        self.assertEqual(overall["proper_refusals"], 1)
        self.assertEqual(overall["gap_soft_refusals"], 1)
        self.assertEqual(overall["gap_answered"], 1)
        self.assertEqual(overall["false_refusals"], 0)
        self.assertEqual(overall["truncated"], 1)
        self.assertEqual(profile["rows"][3]["context"][0]["text"], "фрагмент")

    def test_diagnose_soft_refusal_on_gap(self) -> None:
        row = {"in_base": False, "refused": False, "refusal_kind": generation.SOFT_REFUSAL}
        self.assertEqual(evaluation.diagnose(row), "пробел в данных, отказ без согласованной фразы")


class JudgeTests(unittest.TestCase):
    """StubJudge: отказ, correctness, faithfulness."""

    def test_refusal_is_faithful(self) -> None:
        score = judge.StubJudge().faithfulness("В базе знаний ответа нет", "любой контекст")
        self.assertEqual(score.score, 5.0)

    def test_correctness_for_gap(self) -> None:
        stub = judge.StubJudge()
        self.assertEqual(stub.correctness("В базе знаний ответа нет", "в базе знаний ответа нет; правильное поведение — отказ").score, 1.0)
        self.assertEqual(stub.correctness("Да, есть сертификаты", "в базе знаний ответа нет; правильное поведение — отказ").score, 0.0)

    def test_correctness_by_gold_overlap(self) -> None:
        stub = judge.StubJudge()
        gold = "превышено число одновременных просмотров по тарифу; нужно остановить просмотр"
        answer = "Превышено число одновременных просмотров по тарифу."
        self.assertEqual(stub.correctness(answer, gold).score, 1.0)


if __name__ == "__main__":
    unittest.main()
