import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from groq import APIStatusError as GroqAPIStatusError
from groq import RateLimitError as GroqRateLimitError
from fastapi.testclient import TestClient
from pypdf import PdfReader

import main
from main import app
from prompts import PROMPTS, SERVICE_SCOPE_PROMPTS, TASK_INPUT_PROMPT
from services.groq_client import (
    AIConfigurationError,
    AIEmptyResponseError,
    AIProviderAPIError,
    AIRateLimitError,
    COMPREHENSIVE_QUIZ_SYSTEM_PROMPT,
    CORRECTION_SYSTEM_PROMPT,
    MODEL,
    OPENAI_MODEL,
    QUIZ_SYSTEM_PROMPT,
    QUIZ_TEXT_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
    TRANSLATION_SYSTEM_PROMPT,
    extract_pdf_page_text_with_vision,
    generate_ai_task,
)


class AITaskAPITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    @patch("main.generate_ai_task", return_value="ملخص تجريبي")
    def test_ai_task_returns_provider_result(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={"service": "summarize", "text": "نص للاختبار"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"result": "ملخص تجريبي"})
        generate.assert_called_once_with("summarize", "نص للاختبار")

    @patch("main.generate_ai_task", return_value="ملخص بنقاط")
    def test_ai_task_passes_extra_instructions_separately_from_source(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "summarize",
                "text": "النص الأصلي",
                "task_instructions": "لخصه على شكل نقاط",
            },
        )

        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(
            "summarize",
            "النص الأصلي",
            task_instructions="لخصه على شكل نقاط",
        )

    def test_ai_task_rejects_overlong_extra_instructions(self):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "summarize",
                "text": "النص الأصلي",
                "task_instructions": "ت" * (main.MAX_USER_PROMPT_CHARS + 1),
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_ai_task_maps_provider_errors_to_http_responses(self):
        failures = (
            (AIConfigurationError("missing key"), 503),
            (AIRateLimitError("rate limited"), 503),
            (AIEmptyResponseError("empty response"), 502),
            (AIProviderAPIError("provider failed"), 502),
        )
        for error, expected_status in failures:
            with self.subTest(error=type(error).__name__):
                with patch("main.generate_ai_task", side_effect=error):
                    with patch("main.logger.warning"), patch(
                        "main.logger.error"
                    ), patch("main.logger.exception"):
                        response = self.client.post(
                            "/api/ai-task",
                            json={"service": "summarize", "text": "نص للاختبار"},
                        )

                self.assertEqual(response.status_code, expected_status)

    @patch("main.generate_task_result")
    def test_ai_task_includes_fallback_status_without_provider_details(self, generate):
        def result_with_fallback(*args, fallback_callback, **kwargs):
            fallback_callback()
            return "ملخص تجريبي"

        generate.side_effect = result_with_fallback
        response = TestClient(app).post(
            "/api/ai-task",
            json={"service": "summarize", "text": "نص للاختبار"},
        )

        self.assertEqual(
            response.json(),
            {"result": "ملخص تجريبي", "fallback_used": True},
        )
        self.assertNotIn("Groq", response.text)
        self.assertNotIn("OpenAI", response.text)

    @patch("main.generate_task_result")
    def test_ai_task_stream_sends_fallback_event_before_result(self, generate):
        def result_with_fallback(*args, fallback_callback, **kwargs):
            fallback_callback()
            return "ملخص تجريبي"

        generate.side_effect = result_with_fallback
        response = self.client.post(
            "/api/ai-task",
            headers={"Accept": "text/event-stream"},
            json={"service": "summarize", "text": "نص للاختبار"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertLess(
            response.text.index("event: fallback"),
            response.text.index("event: result"),
        )
        self.assertNotIn("Groq", response.text)
        self.assertNotIn("OpenAI", response.text)

    def test_home_separates_summary_and_combines_correction_and_translation(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text.count('class="service-card"'), 6)
        self.assertIn('data-service="text-tools"', response.text)
        self.assertIn('data-service="summarize"', response.text)
        self.assertIn('data-service="mindmap"', response.text)
        self.assertNotIn('data-service="correct"', response.text)
        self.assertNotIn('data-service="translate"', response.text)
        self.assertIn('data-text-task="correct"', response.text)
        self.assertIn('data-text-task="translate"', response.text)
        self.assertNotIn('data-text-task="summarize"', response.text)
        self.assertIn("قد تتم معالجة الطلب عبر خدمة خارجية", response.text)
        self.assertIn('id="promptInput"', response.text)
        self.assertNotIn('id="taskInstructions"', response.text)

    def test_pdf_translation_excerpt_can_omit_page_labels(self):
        page_text = "ن" * 1000

        translated_source = main.select_pdf_text(
            [page_text],
            500,
            include_page_headers=False,
        )
        regular_source = main.select_pdf_text([page_text], 500)

        self.assertNotIn("[صفحة", translated_source)
        self.assertIn("[صفحة", regular_source)

    def test_pdf_page_renderer_produces_a_jpeg(self):
        pdf = main.FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(text="PDF page")

        image = main.render_pdf_page_image(bytes(pdf.output()), 1)

        self.assertTrue(image.startswith(b"\xff\xd8"))

    def test_translation_batch_stops_at_sentence_boundary(self):
        source = ("الجملة الأولى في الملف. " * 100) + ("الجملة الأخيرة")
        batch, next_offset, has_more = main.select_translation_batch(
            source,
            0,
            max_chars=300,
        )

        self.assertTrue(batch.endswith("."))
        self.assertLessEqual(next_offset, 300)
        self.assertTrue(has_more)

    def test_clean_translation_response_removes_model_intro(self):
        result = (
            "سأقوم بترجمة النص التالي:\n"
            "The university provides academic services."
        )

        self.assertEqual(
            main.clean_translation_response(result),
            "The university provides academic services.",
        )

        same_line_result = (
            "في هذا النص سأقوم بالترجمة. The university provides services."
        )
        self.assertEqual(
            main.clean_translation_response(same_line_result),
            "The university provides services.",
        )

        multiline_result = (
            "سأقوم بترجمة النص التالي:\n"
            "The university provides academic services."
        )
        self.assertEqual(
            main.clean_translation_response(multiline_result),
            "The university provides academic services.",
        )

    def test_clean_translation_response_removes_arabic_leak_and_duplicate_paragraph(self):
        result = (
            "The university provides services.\n\n"
            "توفر الجامعة الخدمات الأكاديمية للطلاب.\n\n"
            "The university provides services."
        )

        self.assertEqual(
            main.clean_translation_response(result),
            "The university provides services.",
        )

    def test_clean_pdf_text_removes_repeated_page_headers_and_overlap(self):
        cleaned = main.clean_pdf_text_for_translation([
            "صفحة 1\nUniversity education.",
            "صفحة 2\nUniversity education.\nThis is the continuation.",
        ])

        self.assertNotIn("صفحة 1", cleaned)
        self.assertNotIn("صفحة 2", cleaned)
        self.assertEqual(
            cleaned,
            "University education.\nThis is the continuation.",
        )

    @patch("main.generate_ai_task")
    def test_mind_map_topic_route_uses_local_template(self, generate):
        response = self.client.post(
            "/api/mindmap",
            data={
                "topic": "الطاقة الشمسية",
            },
        )

        self.assertEqual(response.status_code, 200)
        mind_map = response.json()["mind_map"]
        self.assertEqual(mind_map["title"], "الطاقة الشمسية")
        self.assertEqual(
            [branch["title"] for branch in mind_map["branches"]],
            ["التعريف", "العناصر", "الخصائص", "الخطوات", "الأمثلة", "الخلاصة"],
        )
        self.assertTrue(all(branch["points"] == [] for branch in mind_map["branches"]))
        self.assertEqual(mind_map["takeaways"], [])
        generate.assert_not_called()

    @patch("main.build_topic_mind_map")
    def test_mind_map_pdf_upload_is_not_supported(self, build_topic_mind_map):
        response = self.client.post(
            "/api/mindmap",
            files={"file": ("garbled.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "رفع PDF غير مدعوم لإنشاء المخطط الذهني. اكتب اسم الموضوع فقط.",
        )
        build_topic_mind_map.assert_not_called()

    @patch("main.generate_ai_task")
    def test_mind_map_accepts_english_topic(self, generate):
        response = self.client.post(
            "/api/mindmap",
            data={
                "topic": "The solar system",
            },
        )

        self.assertEqual(response.status_code, 200)
        mind_map = response.json()["mind_map"]
        self.assertEqual(mind_map["title"], "The solar system")
        self.assertEqual(len(mind_map["branches"]), 6)
        generate.assert_not_called()

    @patch("main.render_mind_map_pdf", return_value=b"%PDF-1.4 test")
    def test_mind_map_pdf_route_passes_edited_content_to_renderer(self, render_pdf):
        mind_map = {
            "title": "مخطط معدل",
            "branches": [{"title": "فرع معدل", "points": ["نقطة معدلة"]}],
            "takeaways": ["خلاصة"],
        }

        response = self.client.post("/api/mindmap/pdf", json=mind_map)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertEqual(response.content, b"%PDF-1.4 test")
        render_pdf.assert_called_once_with(
            "مخطط معدل",
            [{"title": "فرع معدل", "points": ["نقطة معدلة"]}],
            ["خلاصة"],
            main.PDF_FONT_PATH,
        )

    def test_mind_map_pdf_route_generates_landscape_arabic_pdf(self):
        response = self.client.post(
            "/api/mindmap/pdf",
            json={
                "title": "مخطط الطاقة",
                "branches": [
                    {
                        "title": "الطاقة الشمسية",
                        "points": ["تنتج الكهرباء وتقلل التلوث."],
                    }
                ],
                "takeaways": ["مصادر الطاقة المتجددة مفيدة."],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b"%PDF-"))
        reader = PdfReader(BytesIO(response.content))
        page = reader.pages[0]
        self.assertGreater(float(page.mediabox.width), float(page.mediabox.height))
        self.assertIn("مخطط", page.extract_text())

    def test_generate_pdf_returns_arabic_pdf_attachment(self):
        response = self.client.post(
            "/api/generate-pdf",
            json={"text": "مرحباً بالعالم، هذا اختبار لملف PDF عربي."},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertIn("Digital-AI-Result.pdf", response.headers["content-disposition"])
        self.assertTrue(response.content.startswith(b"%PDF-"))
        reader = PdfReader(BytesIO(response.content))
        self.assertEqual(len(reader.pages), 1)
        self.assertIn("مرحباً", reader.pages[0].extract_text())

    @patch("main.FPDF")
    def test_generate_pdf_preserves_received_text(self, pdf_class):
        pdf = pdf_class.return_value
        pdf.output.return_value = b"%PDF-1.4"
        text = (
            "Student's topic or question: Translate hello\n"
            "The Translation: Hello world."
        )

        response = self.client.post(
            "/api/generate-pdf",
            json={"text": text},
        )

        self.assertEqual(response.status_code, 200)
        pdf.multi_cell.assert_called_once_with(w=0, h=8, text=text, align="L")

    @patch("main.FPDF")
    def test_generate_pdf_uses_left_to_right_alignment_for_english(self, pdf_class):
        pdf = pdf_class.return_value
        pdf.output.return_value = b"%PDF-1.4"

        response = self.client.post(
            "/api/generate-pdf",
            json={"text": "Translation: Hello world."},
        )

        self.assertEqual(response.status_code, 200)
        pdf.set_text_shaping.assert_called_once_with(
            use_shaping_engine=True,
            direction="ltr",
            script="latn",
            language="eng",
        )
        pdf.multi_cell.assert_called_once_with(
            w=0,
            h=8,
            text="Translation: Hello world.",
            align="L",
        )

    @patch("main.FPDF")
    def test_generate_pdf_keeps_right_to_left_alignment_for_arabic(self, pdf_class):
        pdf = pdf_class.return_value
        pdf.output.return_value = b"%PDF-1.4"

        response = self.client.post(
            "/api/generate-pdf",
            json={"text": "الترجمة: مرحباً بالعالم"},
        )

        self.assertEqual(response.status_code, 200)
        pdf.set_text_shaping.assert_called_once_with(
            use_shaping_engine=True,
            direction="rtl",
            script="arab",
            language="ara",
        )
        pdf.multi_cell.assert_called_once_with(
            w=0,
            h=8,
            text="الترجمة: مرحباً بالعالم",
            align="R",
        )

    def test_generate_pdf_rejects_empty_text(self):
        response = self.client.post(
            "/api/generate-pdf",
            json={"text": "   "},
        )

        self.assertEqual(response.status_code, 400)

    @patch("main.generate_ai_task", return_value="اقتراح متابعة")
    def test_ai_task_merges_context_for_interactive_service(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "ideas",
                "text": "اقترح خطوات تالية",
                "context": "رد سابق",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            generate.call_args.args,
            (
                "ideas",
                "بناءً على الرد السابق التالي:\nرد سابق\n\n"
                "أجب على هذا الطلب الجديد:\nاقترح خطوات تالية",
            ),
        )
        self.assertTrue(callable(generate.call_args.kwargs["on_fallback"]))

    @patch("main.generate_ai_task", return_value="اقتراح متابعة")
    def test_ai_task_limits_context_to_1000_characters(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "quiz",
                "text": "طلب جديد",
                "context": "س" * 1001,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            generate.call_args.args[1],
            "بناءً على الرد السابق التالي:\n"
            f"{'س' * 1000}\n\n"
            "أجب على هذا الطلب الجديد:\nطلب جديد",
        )
        self.assertEqual(generate.call_args.kwargs, {"quiz_mode": "interactive"})

    @patch("main.generate_ai_task", return_value="1. السؤال؟\nالإجابة: نعم")
    def test_ai_task_accepts_text_quiz_mode(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={"service": "quiz", "text": "موضوع للاختبار", "quiz_mode": "text"},
        )

        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(
            "quiz",
            "موضوع للاختبار",
            quiz_mode="text",
        )

    @patch("main.generate_ai_task", return_value='{"questions":[]}')
    def test_comprehensive_quiz_requests_twenty_text_questions(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "quiz_comprehensive",
                "text": "موضوع للاختبار",
            },
        )

        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(
            "quiz_comprehensive",
            "موضوع للاختبار",
            question_count=20,
        )

    @patch(
        "main.generate_ai_task",
        return_value='{"out_of_scope":"هذا الطلب خارج نطاق إنشاء الاختبار."}',
    )
    def test_comprehensive_quiz_preserves_out_of_scope_response(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "quiz_comprehensive",
                "text": "موضوع للاختبار",
                "task_instructions": "اكتب برنامجاً كاملاً",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["result"],
            '{"out_of_scope":"هذا الطلب خارج نطاق إنشاء الاختبار."}',
        )
        generate.assert_called_once_with(
            "quiz_comprehensive",
            "موضوع للاختبار",
            question_count=20,
            task_instructions="اكتب برنامجاً كاملاً",
        )

    @patch("main.generate_ai_task", return_value='{"question":"سؤال جديد؟",'
           '"options":["أ","ب","ج","د"],"correct_answer":"أ"}')
    def test_interactive_quiz_passes_previous_questions(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "quiz",
                "text": "موضوع للاختبار",
                "previous_questions": ["سؤال سابق؟"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            generate.call_args.kwargs,
            {
                "quiz_mode": "interactive",
                "previous_questions": ["سؤال سابق؟"],
            },
        )

    @patch(
        "main.generate_ai_task",
        side_effect=[
            (
                '{"question":"ما عاصمة فرنسا؟","options":["باريس","روما",'
                '"مدريد","لندن"],"correct_answer":"باريس"}'
            ),
            (
                '{"question":"ما عاصمة إيطاليا؟","options":["روما","باريس",'
                '"مدريد","لندن"],"correct_answer":"روما"}'
            ),
        ],
    )
    def test_interactive_quiz_retries_a_repeated_question(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "quiz",
                "text": "موضوع للاختبار",
                "previous_questions": ["ما عاصمة فرنسا؟"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("ما عاصمة إيطاليا؟", response.json()["result"])
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(
            generate.call_args.kwargs["previous_questions"],
            ["ما عاصمة فرنسا؟", "ما عاصمة فرنسا؟"],
        )

    @patch(
        "main.generate_ai_task",
        return_value=(
            'النتيجة:\n```json\n'
            '[{"question":"سؤال؟","options":["أ","ب","ج","د"],'
            '"correct_answer":"أ"},'
            '{"question":"سؤال آخر؟","options":["هـ","و","ز","ح"],'
            '"correct_answer":"هـ"}]\n```\nانتهى'
        ),
    )
    def test_comprehensive_quiz_cleans_wrapped_json_array_response(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "quiz_comprehensive",
                "text": "موضوع للاختبار",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "result": (
                    '[{"question":"سؤال؟","options":["أ","ب","ج","د"],'
                    '"correct_answer":"أ"},'
                    '{"question":"سؤال آخر؟","options":["هـ","و","ز","ح"],'
                    '"correct_answer":"هـ"}]'
                )
            },
        )

    @patch(
        "main.generate_ai_task",
        return_value='```json\n{"question":"سؤال؟","options":["أ","ب","ج","د"],'
        '"correct_answer":"أ"}\n```',
    )
    def test_interactive_quiz_cleans_wrapped_json_response(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={"service": "quiz", "text": "موضوع للاختبار"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "result": (
                    '{"question":"سؤال؟","options":["أ","ب","ج","د"],'
                    '"correct_answer":"أ"}'
                )
            },
        )
        generate.assert_called_once_with(
            "quiz",
            "موضوع للاختبار",
            quiz_mode="interactive",
        )

    def test_ai_task_rejects_unknown_quiz_mode(self):
        response = self.client.post(
            "/api/ai-task",
            json={"service": "quiz", "text": "موضوع", "quiz_mode": "unknown"},
        )

        self.assertEqual(response.status_code, 422)

    @patch("main.generate_ai_task", return_value="نص مترجم")
    def test_ai_task_ignores_context_for_non_interactive_service(self, generate):
        response = self.client.post(
            "/api/ai-task",
            json={
                "service": "translate",
                "text": "Translate this",
                "context": "previous response",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(generate.call_args.args, ("translate", "Translate this"))
        self.assertTrue(callable(generate.call_args.kwargs["on_fallback"]))

    def test_ai_task_rejects_unknown_service(self):
        response = self.client.post(
            "/api/ai-task",
            json={"service": "unknown", "text": "نص للاختبار"},
        )

        self.assertEqual(response.status_code, 422)

    def test_ai_task_rejects_blank_text(self):
        response = self.client.post(
            "/api/ai-task",
            json={"service": "summarize", "text": "   "},
        )

        self.assertEqual(response.status_code, 400)

    @patch("main.generate_ai_task", return_value="ملخص من ملف PDF")
    @patch("main.PdfReader")
    def test_ai_task_upload_extracts_pdf_text(self, pdf_reader, generate):
        pdf_reader.return_value.pages = [
            SimpleNamespace(
                extract_text=lambda: "ن" * 100 + " نص مستخرج من ملف PDF"
            )
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "summarize", "text": ""},
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"result": "ملخص من ملف PDF"})
        generated_text = generate.call_args.args[1]
        self.assertIn(main.PDF_SOURCE_LABEL, generated_text)
        self.assertTrue(generated_text.endswith("نص مستخرج من ملف PDF"))

    @patch("main.generate_ai_task", return_value="ملخص بنقاط")
    @patch("main.PdfReader")
    def test_ai_task_upload_treats_the_written_request_as_pdf_instructions(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "مصدر PDF " + "ن" * 100)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={
                "service": "summarize",
                "text": "لخصه على شكل نقاط",
            },
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(main.PDF_SOURCE_LABEL, generate.call_args.args[1])
        self.assertIn("مصدر PDF", generate.call_args.args[1])
        self.assertEqual(
            generate.call_args.kwargs,
            {"task_instructions": "لخصه على شكل نقاط"},
        )

    @patch("main.generate_ai_task", return_value="Solar energy produces electricity.")
    @patch("main.PdfReader")
    def test_translation_pdf_keeps_instructions_out_of_the_source(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "تنتج الطاقة الشمسية الكهرباء.")
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={
                "service": "translate",
                "text": "حافظ على المصطلحات العلمية",
            },
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        response_data = response.json()
        self.assertEqual(
            response_data["result"],
            "Solar energy produces electricity.",
        )
        self.assertFalse(response_data["translation_has_more"])
        self.assertEqual(
            generate.call_args.args,
            ("translate", "تنتج الطاقة الشمسية الكهرباء."),
        )
        self.assertEqual(
            generate.call_args.kwargs["task_instructions"],
            "حافظ على المصطلحات العلمية",
        )

    @patch("main.generate_ai_task", return_value="ترجمة دفعة")
    @patch("main.PdfReader")
    def test_translation_pdf_returns_second_3000_character_batch(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "ن" * 6000)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={
                "service": "translate",
                "text": "",
                "translation_offset": "3000",
            },
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["translation_offset"], 6000)
        self.assertFalse(response.json()["translation_has_more"])
        translated_source = generate.call_args.args[1]
        self.assertEqual(len(translated_source), 3000)
        self.assertTrue(translated_source.startswith("ن"))
        self.assertEqual(generate.call_args.kwargs["task_instructions"], "")

    @patch("main.generate_task_result")
    @patch("main.PdfReader")
    def test_ai_task_pdf_stream_reports_fallback_before_result(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "مصدر PDF " + "ن" * 100)
        ]

        def result_with_fallback(*args, fallback_callback, **kwargs):
            fallback_callback()
            return "ملخص من الملف"

        generate.side_effect = result_with_fallback
        response = self.client.post(
            "/api/ai-task/upload",
            headers={"Accept": "text/event-stream"},
            data={"service": "summarize", "text": "لخصه"},
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertLess(
            response.text.index("event: fallback"),
            response.text.index("event: result"),
        )

    @patch("main.generate_ai_task")
    @patch("main.PdfReader")
    def test_ai_task_upload_rejects_overlong_pdf_instructions(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "مصدر PDF")
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={
                "service": "summarize",
                "text": "ت" * (main.MAX_USER_PROMPT_CHARS + 1),
            },
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 422)
        generate.assert_not_called()

    @patch("main.generate_ai_task", return_value="أفكار إضافية")
    @patch("main.PdfReader")
    def test_ai_task_upload_merges_context_for_interactive_service(
        self, pdf_reader, generate
    ):
        pdf_text = "موضوع PDF " + "ن" * 100
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: pdf_text)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={
                "service": "quiz",
                "text": "",
                "context": "أسئلة سابقة",
            },
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(
            "quiz",
            "بناءً على الرد السابق التالي:\nأسئلة سابقة\n\n"
            f"أجب على هذا الطلب الجديد:\n{main.PDF_SOURCE_LABEL}{pdf_text}",
            quiz_mode="interactive",
            task_instructions="",
        )

    @patch("main.generate_ai_task", return_value="أسئلة مراجعة نصية")
    @patch("main.PdfReader")
    def test_ai_task_upload_accepts_text_quiz_mode(self, pdf_reader, generate):
        pdf_text = "موضوع PDF " + "ن" * 100
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: pdf_text)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "quiz", "text": "", "quiz_mode": "text"},
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(
            "quiz",
            f"{main.PDF_SOURCE_LABEL}{pdf_text}",
            quiz_mode="text",
            task_instructions="",
        )

    @patch(
        "main.generate_ai_task",
        return_value=(
            '{"question":"سؤال جديد؟","options":["أ","ب","ج","د"],'
            '"correct_answer":"أ"}'
        ),
    )
    @patch("main.PdfReader")
    def test_ai_task_upload_passes_previous_interactive_questions(
        self, pdf_reader, generate
    ):
        pdf_text = "موضوع PDF " + "ن" * 100
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: pdf_text)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={
                "service": "quiz",
                "text": "",
                "quiz_mode": "interactive",
                "previous_questions": '["سؤال سابق؟"]',
            },
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            generate.call_args.kwargs,
            {
                "quiz_mode": "interactive",
                "previous_questions": ["سؤال سابق؟"],
                "task_instructions": "",
            },
        )

    @patch("main.generate_ai_task", return_value='{"questions":[]}')
    @patch("main.PdfReader")
    def test_comprehensive_pdf_quiz_requests_twenty_questions_with_bounded_input(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "P" * 6000)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={
                "service": "quiz_comprehensive",
                "text": "T" * 1000,
            },
            files={"file": ("document.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        generated_text = generate.call_args.args[1]
        self.assertLessEqual(len(generated_text), main.MAX_AI_INPUT_CHARS)
        self.assertIn(main.PDF_SOURCE_LABEL, generated_text)
        self.assertEqual(generate.call_args.kwargs["task_instructions"], "T" * 1000)
        self.assertEqual(
            generate.call_args.kwargs["question_count"],
            20,
        )

    @patch("main.extract_pdf_page_text_with_vision", return_value="نص من الصورة")
    @patch("main.render_pdf_page_image", return_value=b"page-image")
    @patch("main.generate_ai_task", return_value="ملخص من ملف PDF")
    @patch("main.PdfReader")
    def test_ai_task_upload_reads_scanned_pdf_with_vision(
        self, pdf_reader, generate, render_page, extract_vision
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: None)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "summarize", "text": ""},
            files={"file": ("scanned.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "result": "ملخص من ملف PDF",
                "visual_reading_used": True,
            },
        )
        render_page.assert_called_once_with(b"%PDF-1.4 test", 1)
        extract_vision.assert_called_once_with(b"page-image", 1, "")
        self.assertIn("نص من الصورة", generate.call_args.args[1])

    @patch("main.extract_pdf_page_text_with_vision", return_value="نص إضافي بالصورة")
    @patch("main.render_pdf_page_image", return_value=b"page-image")
    @patch("main.generate_ai_task", return_value="ملخص من ملف PDF")
    @patch("main.PdfReader")
    def test_ai_task_upload_combines_native_and_visual_page_text(
        self, pdf_reader, generate, render_page, extract_vision
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "عنوان قصير")
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "summarize", "text": ""},
            files={"file": ("mixed.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        extract_vision.assert_called_once_with(b"page-image", 1, "عنوان قصير")
        generated_text = generate.call_args.args[1]
        self.assertIn("عنوان قصير", generated_text)
        self.assertIn("نص إضافي بالصورة", generated_text)

    @patch("main.render_pdf_page_image")
    @patch("main.PdfReader")
    def test_translation_does_not_use_visual_reading_for_scanned_pdf(
        self, pdf_reader, render_page
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "")
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "translate", "text": ""},
            files={"file": ("scanned.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 400)
        render_page.assert_not_called()

    @patch("main.extract_pdf_page_text_with_vision", return_value="نص مقروء")
    @patch("main.render_pdf_page_image", return_value=b"page-image")
    @patch("main.generate_ai_task", return_value="ملخص من ملف PDF")
    @patch("main.PdfReader")
    def test_ai_task_upload_caps_visual_reading_and_reports_partial_result(
        self, pdf_reader, generate, render_page, extract_vision
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "")
            for _ in range(main.MAX_PDF_VISION_PAGES + 1)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "summarize", "text": ""},
            files={"file": ("scanned.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["visual_reading_used"])
        self.assertTrue(response.json()["visual_reading_partial"])
        self.assertEqual(render_page.call_count, main.MAX_PDF_VISION_PAGES)
        self.assertEqual(extract_vision.call_count, main.MAX_PDF_VISION_PAGES)
        self.assertIn("نص مقروء", generate.call_args.args[1])

    @patch("main.generate_ai_task", return_value="ملخص من ملف PDF")
    @patch("main.PdfReader")
    def test_ai_task_upload_samples_long_pdf_text_within_budget(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(extract_text=lambda: "ن" * 6000)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "summarize", "text": ""},
            files={"file": ("long.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        generated_text = generate.call_args.args[1]
        self.assertLessEqual(len(generated_text), main.MAX_AI_INPUT_CHARS)
        self.assertIn("[صفحة 1]", generated_text)
        self.assertTrue(generated_text.endswith("ن" * 240))

    @patch("main.generate_ai_task", return_value="ملخص من ملف PDF")
    @patch("main.PdfReader")
    def test_ai_task_upload_samples_text_from_beginning_and_end_of_large_pdf(
        self, pdf_reader, generate
    ):
        pdf_reader.return_value.pages = [
            SimpleNamespace(
                extract_text=lambda page=index: f"PAGE-{page}-" + chr(65 + page) * 1000
            )
            for index in range(10)
        ]

        response = self.client.post(
            "/api/ai-task/upload",
            data={"service": "summarize", "text": ""},
            files={"file": ("long.pdf", b"%PDF-1.4 test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        generated_text = generate.call_args.args[1]
        self.assertLessEqual(len(generated_text), main.MAX_AI_INPUT_CHARS)
        self.assertIn("[صفحة 1]", generated_text)
        self.assertIn("[صفحة 10]", generated_text)
        self.assertIn("PAGE-0-", generated_text)
        self.assertIn("J" * 20, generated_text)


class AIClientRoutingTests(unittest.TestCase):
    @patch("services.groq_client.get_openai_client")
    def test_pdf_vision_extraction_sends_image_to_openai(self, get_openai_client):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="النص المقروء من الصورة")
                )
            ]
        )
        get_openai_client.return_value = client

        result = extract_pdf_page_text_with_vision(
            b"image-bytes",
            page_number=2,
            existing_text="عنوان موجود",
        )

        self.assertEqual(result, "النص المقروء من الصورة")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], OPENAI_MODEL)
        self.assertIn("عنوان موجود", request["messages"][1]["content"][0]["text"])
        self.assertEqual(
            request["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,aW1hZ2UtYnl0ZXM=",
        )

    @patch("services.groq_client.get_openai_client")
    @patch("services.groq_client.get_groq_client")
    def test_groq_rate_limit_retries_once_with_openai(
        self, get_groq_client, get_openai_client
    ):
        groq_client = Mock()
        groq_client.chat.completions.create.side_effect = GroqRateLimitError(
            "rate limit",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://api.groq.com"),
            ),
            body=None,
        )
        get_groq_client.return_value = groq_client

        openai_client = Mock()
        openai_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  ملخص  "))]
        )
        get_openai_client.return_value = openai_client
        on_fallback = Mock()

        result = generate_ai_task(
            "correct",
            "نص للاختبار",
            on_fallback=on_fallback,
        )

        self.assertEqual(result, "ملخص")
        groq_kwargs = groq_client.chat.completions.create.call_args.kwargs
        openai_kwargs = openai_client.chat.completions.create.call_args.kwargs
        self.assertEqual(openai_kwargs["model"], OPENAI_MODEL)
        self.assertEqual(openai_kwargs["max_completion_tokens"], groq_kwargs["max_tokens"])
        self.assertEqual(openai_kwargs["messages"], groq_kwargs["messages"])
        self.assertNotIn("max_tokens", openai_kwargs)
        on_fallback.assert_called_once()
        get_groq_client.assert_called_once()
        get_openai_client.assert_called_once()

    @patch("services.groq_client.get_openai_client")
    @patch("services.groq_client.get_groq_client")
    def test_groq_server_error_retries_once_with_openai(
        self, get_groq_client, get_openai_client
    ):
        groq_client = Mock()
        groq_client.chat.completions.create.side_effect = GroqAPIStatusError(
            "temporary service error",
            response=httpx.Response(
                503,
                request=httpx.Request("POST", "https://api.groq.com"),
            ),
            body=None,
        )
        get_groq_client.return_value = groq_client

        openai_client = Mock()
        openai_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="تم"))]
        )
        get_openai_client.return_value = openai_client

        self.assertEqual(generate_ai_task("correct", "نص للاختبار"), "تم")
        groq_client.chat.completions.create.assert_called_once()
        openai_client.chat.completions.create.assert_called_once()

    @patch("services.groq_client.get_openai_client")
    @patch("services.groq_client.get_groq_client")
    def test_groq_client_error_does_not_fallback_unless_transient(
        self, get_groq_client, get_openai_client
    ):
        groq_client = Mock()
        groq_client.chat.completions.create.side_effect = GroqAPIStatusError(
            "unauthorized",
            response=httpx.Response(
                401,
                request=httpx.Request("POST", "https://api.groq.com"),
            ),
            body=None,
        )
        get_groq_client.return_value = groq_client

        with self.assertRaises(AIProviderAPIError):
            generate_ai_task("correct", "نص للاختبار")

        get_openai_client.assert_not_called()

    @patch("services.groq_client.get_openai_client")
    @patch("services.groq_client.get_groq_client")
    def test_translation_uses_academic_translation_prompt(
        self, get_client, openai_client
    ):
        client = Mock()
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Translated text"))]
        )
        client.chat.completions.create.return_value = completion
        get_client.return_value = client

        generate_ai_task("translate", "Hello from the university")

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertTrue(
            kwargs["messages"][0]["content"].startswith(TRANSLATION_SYSTEM_PROMPT)
        )
        self.assertIn(
            SERVICE_SCOPE_PROMPTS["translate"],
            kwargs["messages"][0]["content"],
        )
        self.assertIn(TASK_INPUT_PROMPT, kwargs["messages"][0]["content"])
        self.assertEqual(
            TRANSLATION_SYSTEM_PROMPT,
            PROMPTS["translate"],
        )
        self.assertEqual(
            TRANSLATION_SYSTEM_PROMPT,
            (
                "أنت مترجم أكاديمي. ترجم النص التالي إلى الإنجليزية حرفياً قدر الإمكان "
                "دون تلخيص أو إعادة صياغة أو إضافة مقدمات أو شروح. لا تكرر الترجمة أو "
                "النص العربي السابق. أخرج الترجمة الإنجليزية فقط."
            ),
        )
        self.assertNotIn("Translation", TRANSLATION_SYSTEM_PROMPT)
        self.assertIn("Hello from the university", kwargs["messages"][1]["content"])
        self.assertIn("رسالة المستخدم", kwargs["messages"][1]["content"])
        get_client.assert_called_once()
        openai_client.assert_not_called()

    @patch("services.groq_client.get_groq_client")
    def test_translation_sends_instructions_separately_from_source(self, get_client):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Solar energy produces electricity.")
                )
            ]
        )
        get_client.return_value = client

        result = generate_ai_task(
            "translate",
            "تنتج الطاقة الشمسية الكهرباء.",
            task_instructions="حافظ على المصطلحات العلمية",
        )

        messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(result, "Solar energy produces electricity.")
        self.assertEqual([message["role"] for message in messages], [
            "system",
            "user",
            "user",
        ])
        self.assertEqual(messages[1]["content"], "حافظ على المصطلحات العلمية")
        self.assertEqual(messages[2]["content"], "تنتج الطاقة الشمسية الكهرباء.")
        self.assertNotIn("Instructions for the task", messages[2]["content"])
        self.assertNotIn("حافظ على المصطلحات العلمية", messages[2]["content"])
        self.assertIn("رسالة المستخدم الأخيرة فقط", messages[0]["content"])
        get_client.assert_called_once()

    @patch("services.groq_client.get_groq_client")
    def test_translation_continuation_forbids_repeated_intro(self, get_client):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="continued text"))
            ]
        )
        get_client.return_value = client

        generate_ai_task(
            "translate",
            "الجملة التالية",
            task_instructions="",
            translation_is_continuation=True,
            translation_previous_tail="English previous paragraph.",
        )

        system_prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertIn("يواصل ترجمة الملف", system_prompt)
        self.assertIn("لا تكتب مقدمات", system_prompt)
        self.assertIn("ابدأ مباشرة", system_prompt)
        self.assertIn("English previous paragraph.", system_prompt)

    @patch("services.groq_client.get_groq_client")
    @patch("services.groq_client.get_openai_client")
    def test_generate_ai_task_sends_academic_system_prompt(
        self, get_client, groq_client
    ):
        client = Mock()
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  إجابة تجريبية  "))]
        )
        client.chat.completions.create.return_value = completion
        get_client.return_value = client

        result = generate_ai_task(
            "quiz",
            "موضوع للاختبار",
            previous_questions=["ما عاصمة فرنسا؟"],
        )

        self.assertEqual(result, "إجابة تجريبية")
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], OPENAI_MODEL)
        self.assertTrue(kwargs["messages"][0]["content"].startswith(QUIZ_SYSTEM_PROMPT))
        self.assertIn(SERVICE_SCOPE_PROMPTS["quiz"], kwargs["messages"][0]["content"])
        self.assertIn("موضوع للاختبار", kwargs["messages"][1]["content"])
        self.assertIn("سؤال اختيار من متعدد واحداً", kwargs["messages"][1]["content"])
        self.assertIn("رسالة المستخدم", kwargs["messages"][1]["content"])
        self.assertIn("ما عاصمة فرنسا؟", kwargs["messages"][1]["content"])
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        get_client.assert_called_once()
        groq_client.assert_not_called()

    @patch("services.groq_client.get_groq_client")
    @patch("services.groq_client.get_openai_client")
    def test_text_quiz_mode_uses_text_prompt_without_json_format(
        self, get_client, groq_client
    ):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="أسئلة نصية"))]
        )
        get_client.return_value = client

        generate_ai_task("quiz", "موضوع للاختبار", quiz_mode="text")

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(
            kwargs["messages"][0],
            {
                "role": "system",
                "content": (
                    f"{QUIZ_TEXT_SYSTEM_PROMPT}\n\n"
                    f"{SERVICE_SCOPE_PROMPTS['quiz']}\n\n"
                    f"{TASK_INPUT_PROMPT}"
                ),
            },
        )
        self.assertNotIn("response_format", kwargs)
        self.assertIn("أربعة أسئلة اختيار من متعدد", kwargs["messages"][1]["content"])
        self.assertIn("قائمة منفصلة بعد الأسئلة", kwargs["messages"][1]["content"])
        self.assertIn("لا تستخدم معلومات من خارج النص", QUIZ_TEXT_SYSTEM_PROMPT)
        get_client.assert_called_once()
        groq_client.assert_not_called()

    @patch("services.groq_client.get_groq_client")
    @patch("services.groq_client.get_openai_client")
    def test_comprehensive_quiz_uses_json_and_requested_count(
        self, get_client, groq_client
    ):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="[]"))]
        )
        get_client.return_value = client

        generate_ai_task(
            "quiz_comprehensive",
            "موضوع للاختبار",
            question_count=20,
        )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertTrue(
            kwargs["messages"][0]["content"].startswith(COMPREHENSIVE_QUIZ_SYSTEM_PROMPT)
        )
        self.assertIn(
            SERVICE_SCOPE_PROMPTS["quiz_comprehensive"],
            kwargs["messages"][0]["content"],
        )
        self.assertIn(TASK_INPUT_PROMPT, kwargs["messages"][0]["content"])
        self.assertIn("حتى 20 أسئلة", kwargs["messages"][1]["content"])
        self.assertNotIn("response_format", kwargs)
        self.assertIn("مصفوفة JSON صالحة فقط", COMPREHENSIVE_QUIZ_SYSTEM_PROMPT)
        self.assertIn("أول محرف [ وآخر محرف ]", COMPREHENSIVE_QUIZ_SYSTEM_PROMPT)
        self.assertIn("حصرياً على النص المقدم", COMPREHENSIVE_QUIZ_SYSTEM_PROMPT)
        self.assertEqual(kwargs["max_completion_tokens"], 8192)
        get_client.assert_called_once()
        groq_client.assert_not_called()

    def test_legacy_text_quiz_prompt_uses_answer_key_after_four_questions(self):
        prompt = PROMPTS["quiz"]

        self.assertIn("exactly 4 multiple-choice review questions", prompt)
        self.assertIn("exactly 4 answer options", prompt)
        self.assertIn("After all questions", prompt)
        self.assertIn("الإجابات الصحيحة:", prompt)

    @patch("services.groq_client.get_groq_client")
    @patch("services.groq_client.get_openai_client")
    def test_non_quiz_requests_do_not_use_json_response_format(
        self, get_client, groq_client
    ):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ملخص"))]
        )
        get_client.return_value = client

        generate_ai_task(
            "summarize",
            "موضوع للاختبار",
            task_instructions="لخصه على شكل نقاط",
        )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertNotIn("response_format", kwargs)
        self.assertTrue(
            kwargs["messages"][0]["content"].startswith(SUMMARY_SYSTEM_PROMPT)
        )
        self.assertIn(TASK_INPUT_PROMPT, kwargs["messages"][0]["content"])
        self.assertIn(
            SERVICE_SCOPE_PROMPTS["summarize"],
            kwargs["messages"][0]["content"],
        )
        self.assertIn("موضوع للاختبار", kwargs["messages"][1]["content"])
        self.assertIn("لخصه على شكل نقاط", kwargs["messages"][1]["content"])
        self.assertEqual(kwargs["model"], OPENAI_MODEL)
        self.assertEqual(kwargs["max_completion_tokens"], 1200)
        self.assertEqual(SUMMARY_SYSTEM_PROMPT, PROMPTS["summarize"])
        self.assertIn("الفكرة المركزية", SUMMARY_SYSTEM_PROMPT)
        self.assertIn("لا تضف معلومات أو استنتاجات غير موجودة", SUMMARY_SYSTEM_PROMPT)
        self.assertIn("بلغة النص الأصلي", SUMMARY_SYSTEM_PROMPT)
        self.assertIn("من دون فرض نسبة ثابتة", SUMMARY_SYSTEM_PROMPT)
        self.assertIn("أخرج الملخص فقط", SUMMARY_SYSTEM_PROMPT)
        get_client.assert_called_once()
        groq_client.assert_not_called()

    @patch("services.groq_client.get_openai_client")
    @patch("services.groq_client.get_groq_client")
    def test_correction_uses_final_result_only_system_prompt(
        self, get_client, openai_client
    ):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="النص المصحح"))]
        )
        get_client.return_value = client

        generate_ai_task("correct", "نص للاختبار")

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertTrue(
            kwargs["messages"][0]["content"].startswith(CORRECTION_SYSTEM_PROMPT)
        )
        self.assertIn(
            SERVICE_SCOPE_PROMPTS["correct"],
            kwargs["messages"][0]["content"],
        )
        self.assertEqual(
            CORRECTION_SYSTEM_PROMPT,
            "أنت مدقق لغوي. صحح الأخطاء اللغوية في النص التالي.",
        )
        self.assertIn("نص للاختبار", kwargs["messages"][1]["content"])
        self.assertEqual(kwargs["model"], MODEL)
        get_client.assert_called_once()
        openai_client.assert_not_called()

    @patch("services.groq_client.get_groq_client")
    def test_out_of_scope_ideas_request_is_marked_as_out_of_scope(
        self, get_client
    ):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"out_of_scope":"هذا الطلب خارج نطاق اقتراح الأفكار."}'
                    )
                )
            ]
        )
        get_client.return_value = client

        generate_ai_task(
            "ideas",
            "الموضوع",
            task_instructions="اكتب برنامجاً كاملاً وشغّله",
        )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertIn("خارج نطاق اقتراح الأفكار", kwargs["messages"][0]["content"])
        self.assertIn("اكتب برنامجاً كاملاً وشغّله", kwargs["messages"][1]["content"])

    @patch("services.groq_client.get_groq_client")
    @patch("services.groq_client.get_openai_client")
    def test_single_message_can_contain_task_instructions_and_source(
        self, get_client, groq_client
    ):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ملخص بنقاط"))]
        )
        get_client.return_value = client

        generate_ai_task(
            "summarize",
            "لخّص هذا النص على شكل نقاط: الطاقة الشمسية مصدر متجدد للطاقة.",
        )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertIn(TASK_INPUT_PROMPT, kwargs["messages"][0]["content"])
        self.assertIn(
            "لخّص هذا النص على شكل نقاط: الطاقة الشمسية مصدر متجدد للطاقة.",
            kwargs["messages"][1]["content"],
        )
        self.assertIn("رسالة المستخدم", kwargs["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
