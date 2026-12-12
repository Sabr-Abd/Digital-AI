import json
import logging
import re
import unicodedata
from io import BytesIO
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Callable, Optional

import img2pdf
import pypdfium2 as pdfium
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fpdf import FPDF
from fpdf.errors import FPDFException
from pydantic import BaseModel, Field
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from services.groq_client import (
    AIService,
    AIConfigurationError,
    AIEmptyResponseError,
    AIProviderAPIError,
    AIRateLimitError,
    OPENAI_SERVICES,
    QuizMode,
    extract_pdf_page_text_with_vision,
    generate_ai_task,
)
from services.mindmap import (
    MAX_BRANCHES,
    MAX_POINT_LENGTH,
    MAX_POINTS_PER_BRANCH,
    build_topic_mind_map,
    render_mind_map_pdf,
)


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
PDF_FONT_PATH = STATIC_DIR / "fonts" / "Amiri-Regular.ttf"
logger = logging.getLogger(__name__)

app = FastAPI(title="Digital")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

templates = Jinja2Templates(directory=TEMPLATES_DIR)
MAX_AI_INPUT_CHARS = 5000
MAX_USER_PROMPT_CHARS = 1000
MAX_PREVIOUS_QUIZ_QUESTIONS = 19
MAX_PREVIOUS_QUESTION_CHARS = 300
PDF_EXCERPT_CHARS = 480
MAX_TRANSLATION_PDF_PAGES = 5
MAX_AI_PDF_BYTES = 10 * 1024 * 1024
MIN_PDF_PAGE_TEXT_CHARS = 80
MAX_PDF_VISION_PAGES = 10
PDF_SOURCE_LABEL = "مصدر الملف (مقتطفات موزعة من صفحات PDF):\n"


class AITaskRequest(BaseModel):
    service: AIService
    text: str
    context: Optional[str] = None
    quiz_mode: QuizMode = "interactive"
    task_instructions: str = Field(default="", max_length=MAX_USER_PROMPT_CHARS)
    previous_questions: list[str] = Field(
        default_factory=list,
        max_length=MAX_PREVIOUS_QUIZ_QUESTIONS,
    )


class PDFGenerationRequest(BaseModel):
    text: str


class MindMapBranchRequest(BaseModel):
    title: str
    points: list[str]


class MindMapPDFRequest(BaseModel):
    title: str
    branches: list[MindMapBranchRequest]
    takeaways: list[str] = Field(default_factory=list)


def is_arabic_text(text: str) -> bool:
    return any(
        unicodedata.name(character, "").startswith("ARABIC LETTER")
        for character in text
    )


def clean_pdf_text_for_translation(page_texts: list[str]) -> str:
    cleaned_pages = []
    previous_lines: list[str] = []

    for page_text in page_texts:
        lines = [
            re.sub(r"\s+", " ", line).strip()
            for line in page_text.splitlines()
            if line.strip()
        ]
        def is_page_marker(line: str) -> bool:
            stripped = re.sub(r"\s+", " ", line.strip()).lower()
            if stripped.startswith(("page ", "صفحة ")):
                return any(character.isdigit() for character in stripped)
            return False

        while lines and is_page_marker(lines[0]):
            lines.pop(0)
        while lines and is_page_marker(lines[-1]):
            lines.pop()

        if previous_lines and lines:
            overlap = 0
            max_overlap = min(len(previous_lines), len(lines), 12)
            for count in range(max_overlap, 0, -1):
                if previous_lines[-count:] == lines[:count]:
                    overlap = count
                    break
            if overlap:
                lines = lines[overlap:]

        cleaned_pages.extend(lines)
        previous_lines = lines[-12:] if lines else previous_lines

    merged_lines = []
    for line in cleaned_pages:
        if merged_lines and merged_lines[-1].endswith("-"):
            merged_lines[-1] = merged_lines[-1][:-1] + line
        else:
            merged_lines.append(line)

    return "\n".join(merged_lines).strip()


def select_pdf_text(
    page_texts: list[str],
    max_chars: int,
    include_page_headers: bool = True,
) -> str:
    if max_chars <= 0:
        return ""

    non_empty_pages = [
        (page_number, page_text.strip())
        for page_number, page_text in enumerate(page_texts, start=1)
        if page_text and page_text.strip()
    ]
    full_text_length = sum(len(page_text) for _, page_text in non_empty_pages)
    full_text_length += max(0, len(non_empty_pages) - 1)
    if full_text_length <= max_chars:
        return "\n".join(page_text for _, page_text in non_empty_pages)

    chunks = [
        (page_number, page_text, start)
        for page_number, page_text in non_empty_pages
        for start in range(0, len(page_text), PDF_EXCERPT_CHARS)
    ]
    sample_count = min(
        len(chunks),
        max(1, max_chars // (PDF_EXCERPT_CHARS + 20)),
    )
    if sample_count == 1:
        sample_indexes = [len(chunks) // 2]
    else:
        sample_indexes = [
            round(index * (len(chunks) - 1) / (sample_count - 1))
            for index in range(sample_count)
        ]

    samples = [chunks[index] for index in sample_indexes]
    headers = (
        [f"[صفحة {page_number}]\n" for page_number, _, _ in samples]
        if include_page_headers
        else [""] * sample_count
    )
    content_budget = max_chars - sum(map(len, headers)) - (sample_count - 1)
    if content_budget <= 0:
        return ""
    excerpt_size = min(PDF_EXCERPT_CHARS, content_budget // sample_count)
    excerpts = [
        f"{header}{page_text[start : start + excerpt_size]}"
        for header, (_, page_text, start) in zip(headers, samples)
    ]
    return "\n".join(excerpts)


def render_pdf_page_image(pdf_content: bytes, page_number: int) -> bytes:
    document = pdfium.PdfDocument(pdf_content)
    page = None
    bitmap = None
    try:
        page = document[page_number - 1]
        width, height = page.get_size()
        if width <= 0 or height <= 0:
            raise ValueError("PDF page has invalid dimensions.")
        scale = min(1.5, 1800 / max(width, height))
        bitmap = page.render(scale=scale)
        image = bitmap.to_pil()
        output = BytesIO()
        image.save(output, format="JPEG", quality=80, optimize=True)
        return output.getvalue()
    finally:
        if bitmap is not None:
            bitmap.close()
        if page is not None:
            page.close()
        document.close()


def has_sufficient_pdf_page_text(page_text: str) -> bool:
    return len("".join(page_text.split())) >= MIN_PDF_PAGE_TEXT_CHARS


def generate_task_result(
    service: AIService,
    text: str,
    quiz_mode: QuizMode,
    question_count: int = 20,
    previous_questions: Optional[list[str]] = None,
    task_instructions: Optional[str] = None,
    fallback_callback: Optional[Callable[[], None]] = None,
) -> str:
    if service == "quiz_comprehensive":
        if task_instructions is not None:
            result = _call_ai_task(
                service,
                text,
                question_count=question_count,
                task_instructions=task_instructions,
                fallback_callback=fallback_callback,
            )
        else:
            result = _call_ai_task(
                service,
                text,
                question_count=question_count,
                fallback_callback=fallback_callback,
            )
        return clean_json_array_response(result)
    if service == "quiz":
        if quiz_mode == "interactive" and previous_questions:
            known_questions = list(previous_questions)
            known_question_keys = {
                normalize_quiz_question(question) for question in known_questions
            }
            for _ in range(3):
                if task_instructions is not None:
                    result = _call_ai_task(
                        service,
                        text,
                        quiz_mode=quiz_mode,
                        previous_questions=known_questions,
                        task_instructions=task_instructions,
                        fallback_callback=fallback_callback,
                    )
                else:
                    result = _call_ai_task(
                        service,
                        text,
                        quiz_mode=quiz_mode,
                        previous_questions=known_questions,
                        fallback_callback=fallback_callback,
                    )
                cleaned_result = clean_json_response(result)
                try:
                    question_data = json.loads(cleaned_result)
                except json.JSONDecodeError:
                    return cleaned_result

                question = (
                    question_data.get("question")
                    if isinstance(question_data, dict)
                    else None
                )
                if not isinstance(question, str):
                    return cleaned_result

                question_key = normalize_quiz_question(question)
                if question_key not in known_question_keys:
                    return cleaned_result
                known_questions.append(question)
                known_question_keys.add(question_key)

            raise HTTPException(
                status_code=502,
                detail="تعذر إنشاء سؤال جديد غير مكرر. يرجى المحاولة مجدداً.",
            )

        if task_instructions is not None:
            result = _call_ai_task(
                service,
                text,
                quiz_mode=quiz_mode,
                task_instructions=task_instructions,
                fallback_callback=fallback_callback,
            )
        else:
            result = _call_ai_task(
                service,
                text,
                quiz_mode=quiz_mode,
                fallback_callback=fallback_callback,
            )
        return clean_json_response(result) if quiz_mode == "interactive" else result
    if task_instructions is not None:
        return _call_ai_task(
            service,
            text,
            task_instructions=task_instructions,
            fallback_callback=fallback_callback,
        )
    return _call_ai_task(
        service,
        text,
        fallback_callback=fallback_callback,
    )


def _call_ai_task(
    service: AIService,
    text: str,
    fallback_callback: Optional[Callable[[], None]],
    **kwargs: object,
) -> str:
    if fallback_callback is not None and service not in OPENAI_SERVICES:
        kwargs["on_fallback"] = fallback_callback
    return generate_ai_task(service, text, **kwargs)


def clean_json_response(response: str) -> str:
    cleaned_response = response.lstrip("\ufeff").strip()
    decoder = json.JSONDecoder()
    candidates = []

    for start, character in enumerate(cleaned_response):
        if character != "{":
            continue
        try:
            _, end = decoder.raw_decode(cleaned_response, start)
        except json.JSONDecodeError:
            continue
        candidates.append(cleaned_response[start:end])

    return max(candidates, key=len) if candidates else cleaned_response


def clean_json_array_response(response: str) -> str:
    cleaned_response = response.lstrip("\ufeff").strip()
    decoder = json.JSONDecoder()

    for start, character in enumerate(cleaned_response):
        if character != "[":
            continue
        try:
            value, end = decoder.raw_decode(cleaned_response, start)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return cleaned_response[start:end]

    return cleaned_response


def normalize_quiz_question(question: str) -> str:
    normalized = unicodedata.normalize("NFKC", question).casefold()
    return "".join(character for character in normalized if character.isalnum())


def clean_translation_response(result: str) -> str:
    cleaned = result.strip()
    intro_patterns = (
        "في هذا النص",
        "سأقوم بترجمة",
        "سأترجم",
        "إليك الترجمة",
        "هذه الترجمة",
        "الترجمة:",
        "نص مترجم:",
    )

    lines = cleaned.splitlines()
    if len(lines) > 1 and any(
        lines[0].startswith(pattern) for pattern in intro_patterns
    ):
        cleaned = "\n".join(lines[1:] if len(lines) > 1 else []).strip()
    else:
        for pattern in intro_patterns:
            if cleaned.startswith(pattern):
                punctuation_positions = [
                    position
                    for position in (
                        cleaned.find(":"),
                        cleaned.find("："),
                        cleaned.find("."),
                        cleaned.find("\n"),
                    )
                    if position >= 0
                ]
                if punctuation_positions:
                    prefix_end = min(punctuation_positions)
                    cleaned = cleaned[prefix_end + 1:].lstrip()
                break

    paragraphs = []
    seen_paragraphs = set()
    for paragraph in re.split(r"\n\s*\n+", cleaned):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        lines = []
        for line in paragraph.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            arabic_letters = sum(
                1
                for character in stripped
                if unicodedata.name(character, "").startswith("ARABIC LETTER")
            )
            letters = sum(
                1
                for character in stripped
                if character.isalpha()
            )
            if letters >= 12 and arabic_letters / letters >= 0.85:
                continue
            lines.append(stripped)

        paragraph = " ".join(lines).strip()
        if not paragraph:
            continue
        normalized = re.sub(r"\s+", " ", paragraph).strip().casefold()
        if normalized in seen_paragraphs:
            continue
        seen_paragraphs.add(normalized)
        paragraphs.append(paragraph)

    return "\n\n".join(paragraphs).strip()


def stream_ai_task_response(
    task_runner: Callable[
        [Callable[[], None]],
        dict[str, str | bool | int],
    ],
) -> StreamingResponse:
    events: Queue[tuple[str, dict[str, str | bool | int]] | None] = Queue()

    def run_task() -> None:
        try:
            result = task_runner(lambda: events.put(("fallback", {})))
            events.put(("result", result))
        except HTTPException as exc:
            events.put(("error", {"detail": str(exc.detail)}))
        except Exception:
            logger.exception("Unexpected error while streaming AI task response")
            events.put(
                ("error", {"detail": "تعذر إكمال الطلب. يرجى المحاولة لاحقًا."})
            )
        finally:
            events.put(None)

    def event_stream():
        Thread(target=run_task, daemon=True).start()
        while True:
            event = events.get()
            if event is None:
                break
            event_name, event_data = event
            yield (
                f"event: {event_name}\n"
                f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def validate_previous_questions(questions: list[str]) -> list[str]:
    if len(questions) > MAX_PREVIOUS_QUIZ_QUESTIONS or any(
        not question.strip() or len(question) > MAX_PREVIOUS_QUESTION_CHARS
        for question in questions
    ):
        raise HTTPException(
            status_code=422,
            detail="قائمة الأسئلة السابقة غير صالحة.",
        )
    return [question.strip() for question in questions]


def parse_previous_questions(value: str) -> list[str]:
    try:
        questions = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="تعذر قراءة قائمة الأسئلة السابقة.",
        ) from exc
    if not isinstance(questions, list) or any(
        not isinstance(question, str) for question in questions
    ):
        raise HTTPException(
            status_code=422,
            detail="قائمة الأسئلة السابقة غير صالحة.",
        )
    return validate_previous_questions(questions)


def validate_task_instructions(instructions: str) -> str:
    instructions = instructions.strip()
    if len(instructions) > MAX_USER_PROMPT_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"تعليمات المهمة طويلة جداً. الحد الأقصى {MAX_USER_PROMPT_CHARS} حرف.",
        )
    return instructions


def merge_ai_context(service: AIService, text: str, context: Optional[str]) -> str:
    if service not in ("ideas", "quiz") or not context:
        return text

    previous_response = context.strip()[:1000]
    if not previous_response:
        return text

    return (
        f"بناءً على الرد السابق التالي:\n{previous_response}\n\n"
        f"أجب على هذا الطلب الجديد:\n{text}"
    )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


@app.post("/api/mindmap")
def create_mind_map(
    topic: str = Form(default=""),
    source_text: str = Form(default=""),
    file: Optional[UploadFile] = File(default=None),
) -> dict[str, dict[str, object]]:
    if file:
        raise HTTPException(
            status_code=400,
            detail="رفع PDF غير مدعوم لإنشاء المخطط الذهني. اكتب اسم الموضوع فقط.",
        )
    topic = (topic or source_text).strip()
    if not topic:
        raise HTTPException(
            status_code=400,
            detail="اكتب اسم الموضوع لإنشاء المخطط الذهني.",
        )

    return {"mind_map": build_topic_mind_map(topic)}


@app.post("/api/mindmap/pdf")
def create_mind_map_pdf(request: MindMapPDFRequest) -> Response:
    if not request.title.strip() or len(request.title) > 120:
        raise HTTPException(status_code=422, detail="عنوان المخطط غير صالح.")
    if not 1 <= len(request.branches) <= MAX_BRANCHES:
        raise HTTPException(
            status_code=422,
            detail=f"يجب أن يحتوي المخطط على 1 إلى {MAX_BRANCHES} فروع.",
        )
    if any(
        not branch.title.strip()
        or len(branch.title) > 80
        or len(branch.points) > MAX_POINTS_PER_BRANCH
        or any(not point.strip() or len(point) > MAX_POINT_LENGTH for point in branch.points)
        for branch in request.branches
    ):
        raise HTTPException(
            status_code=422,
            detail="تحقق من عناوين الفروع والنقاط قبل تنزيل المخطط.",
        )
    if len(request.takeaways) > 3 or any(
        not takeaway.strip() or len(takeaway) > MAX_POINT_LENGTH
        for takeaway in request.takeaways
    ):
        raise HTTPException(
            status_code=422,
            detail="تحقق من عناصر الخلاصة قبل تنزيل المخطط.",
        )

    try:
        pdf_content = render_mind_map_pdf(
            request.title,
            [branch.model_dump() for branch in request.branches],
            request.takeaways[:3],
            PDF_FONT_PATH,
        )
    except (FPDFException, OSError, ValueError) as exc:
        logger.exception("Failed to create mind map PDF: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="تعذر إنشاء ملف المخطط الذهني.",
        ) from exc

    return Response(
        content=pdf_content,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="Digital-AI-Mind-Map.pdf"'},
    )


@app.post("/api/generate-pdf")
def generate_pdf(request: PDFGenerationRequest) -> Response:
    text = request.text
    if not text.strip():
        raise HTTPException(status_code=400, detail="لا يوجد نص لإنشاء ملف PDF.")
    if not PDF_FONT_PATH.is_file():
        logger.error("Arabic PDF font is missing: %s", PDF_FONT_PATH)
        raise HTTPException(
            status_code=500,
            detail="تعذر العثور على الخط العربي اللازم لإنشاء ملف PDF.",
        )

    try:
        is_arabic = is_arabic_text(text)
        pdf = FPDF()
        pdf.add_font("Amiri", fname=str(PDF_FONT_PATH))
        pdf.set_text_shaping(
            use_shaping_engine=True,
            direction="rtl" if is_arabic else "ltr",
            script="arab" if is_arabic else "latn",
            language="ara" if is_arabic else "eng",
        )
        pdf.add_page()
        pdf.set_font("Amiri", size=14)
        pdf.multi_cell(w=0, h=8, text=text, align="R" if is_arabic else "L")
        pdf_content = bytes(pdf.output())
    except (FPDFException, OSError, ValueError) as exc:
        logger.exception("Failed to generate Arabic PDF: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="تعذر إنشاء ملف PDF. يرجى المحاولة مجدداً.",
        ) from exc

    return Response(
        content=pdf_content,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="Digital-AI-Result.pdf"'},
    )


@app.post("/api/ai-task", response_model=None)
def ai_task(
    task: AITaskRequest,
    request: Request,
) -> dict[str, str | bool] | StreamingResponse:
    text = task.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="يرجى إدخال النص المراد معالجته.")
    if task.service == "quiz_comprehensive":
        text = text[:MAX_AI_INPUT_CHARS]

    def run_task(
        on_fallback: Callable[[], None],
    ) -> dict[str, str | bool | int]:
        fallback_used = False

        def mark_fallback() -> None:
            nonlocal fallback_used
            fallback_used = True
            on_fallback()

        try:
            request_text = merge_ai_context(task.service, text, task.context)
            result = generate_task_result(
                task.service,
                request_text,
                task.quiz_mode,
                question_count=20,
                task_instructions=(
                    validate_task_instructions(task.task_instructions) or None
                ),
                previous_questions=(
                    validate_previous_questions(task.previous_questions)
                    if task.service == "quiz" and task.quiz_mode == "interactive"
                    else None
                ),
                fallback_callback=mark_fallback,
            )
        except AIConfigurationError as exc:
            raise HTTPException(
                status_code=503,
                detail="الخدمة غير متاحة مؤقتًا. يرجى المحاولة لاحقًا.",
            ) from exc
        except AIRateLimitError as exc:
            logger.warning("AI provider rate limit reached: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="الخدمة مشغولة حالياً. يرجى المحاولة لاحقاً.",
            ) from exc
        except AIEmptyResponseError as exc:
            logger.error("AI provider returned an empty response")
            raise HTTPException(
                status_code=502,
                detail="لم تُرجع خدمة الذكاء الاصطناعي إجابة. يرجى المحاولة مجدداً.",
            ) from exc
        except AIProviderAPIError as exc:
            logger.exception("AI provider API request failed: %s", exc)
            raise HTTPException(
                status_code=502,
                detail="تعذر الحصول على إجابة من خدمة الذكاء الاصطناعي.",
            ) from exc

        response_data = {"result": result}
        if fallback_used:
            response_data["fallback_used"] = True
        return response_data

    if "text/event-stream" in request.headers.get("accept", ""):
        return stream_ai_task_response(run_task)
    return run_task(lambda: None)


@app.post("/api/ai-task/upload", response_model=None)
async def ai_task_upload(
    request: Request,
    service: AIService = Form(...),
    text: str = Form(default=""),
    context: Optional[str] = Form(default=None),
    quiz_mode: QuizMode = Form(default="interactive"),
    previous_questions: str = Form(default="[]"),
    task_instructions: str = Form(default=""),
    file: UploadFile = File(...),
) -> dict[str, str | bool] | StreamingResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="يرجى رفع ملف PDF فقط.")

    if file.content_type not in ("application/pdf", "application/x-pdf"):
        raise HTTPException(status_code=400, detail="يرجى رفع ملف PDF فقط.")

    pdf_content = await file.read(MAX_AI_PDF_BYTES + 1)
    if not pdf_content:
        raise HTTPException(status_code=400, detail="لا يمكن معالجة ملف PDF فارغ.")
    if len(pdf_content) > MAX_AI_PDF_BYTES:
        raise HTTPException(
            status_code=413,
            detail="حجم ملف PDF كبير جداً. الحد الأقصى 10 ميغابايت.",
        )

    try:
        reader = PdfReader(BytesIO(pdf_content))
        if service == "translate" and len(reader.pages) > MAX_TRANSLATION_PDF_PAGES:
            raise HTTPException(
                status_code=413,
                detail="ملف الترجمة يتجاوز الحد المسموح (5 صفحات). يرجى رفع ملف أقصر.",
            )
        extracted_pages = [page.extract_text() or "" for page in reader.pages]
    except (PdfReadError, OSError, ValueError, KeyError) as exc:
        logger.exception("Failed to extract text from uploaded PDF: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="تعذر قراءة ملف PDF. تأكد من أن الملف سليم وغير محمي بكلمة مرور.",
        ) from exc

    if not any(page_text.strip() for page_text in extracted_pages) and (
        service not in OPENAI_SERVICES
    ):
        raise HTTPException(
            status_code=400,
            detail="تعذر استخراج نص من هذا الملف، تأكد أنه يحتوي على نص وليس صوراً",
        )

    user_prompt = validate_task_instructions(text)
    additional_instructions = validate_task_instructions(task_instructions)
    user_instructions = "\n\n".join(
        instruction
        for instruction in (user_prompt, additional_instructions)
        if instruction
    )
    parsed_previous_questions = parse_previous_questions(previous_questions)
    context_overhead = 0
    if service in ("ideas", "quiz") and context and context.strip():
        context_overhead = len(context.strip()[:1000]) + len(
            "بناءً على الرد السابق التالي:\n\nأجب على هذا الطلب الجديد:\n"
        )
    instruction_overhead = len(user_instructions)
    if service != "translate":
        instruction_overhead += len("\n\nتعليمات المستخدم للمهمة:\n")
    source_label_overhead = 0 if service == "translate" else len(PDF_SOURCE_LABEL)
    pdf_budget = (
        MAX_AI_INPUT_CHARS
        - source_label_overhead
        - context_overhead
        - instruction_overhead
    )
    def run_task(on_fallback: Callable[[], None]) -> dict[str, str | bool]:
        fallback_used = False
        visual_reading_used = False
        visual_reading_partial = False

        def mark_fallback() -> None:
            nonlocal fallback_used
            fallback_used = True
            on_fallback()

        try:
            page_texts = extracted_pages.copy()
            if service in OPENAI_SERVICES:
                pages_needing_vision = [
                    page_number
                    for page_number, page_text in enumerate(page_texts, start=1)
                    if not has_sufficient_pdf_page_text(page_text)
                ]
                visual_reading_partial = (
                    len(pages_needing_vision) > MAX_PDF_VISION_PAGES
                )
                for page_number in pages_needing_vision[:MAX_PDF_VISION_PAGES]:
                    try:
                        page_image = render_pdf_page_image(pdf_content, page_number)
                    except (pdfium.PdfiumError, OSError, ValueError) as exc:
                        logger.exception(
                            "Failed to render PDF page %s for visual reading.",
                            page_number,
                        )
                        visual_reading_partial = True
                        continue

                    existing_text = page_texts[page_number - 1]
                    additional_text = extract_pdf_page_text_with_vision(
                        page_image,
                        page_number,
                        existing_text,
                    )
                    visual_reading_used = True
                    if additional_text:
                        page_texts[page_number - 1] = "\n".join(
                            value
                            for value in (existing_text.strip(), additional_text)
                            if value
                        )

                if not any(page_text.strip() for page_text in page_texts):
                    raise HTTPException(
                        status_code=422,
                        detail="لم يتمكن النظام من قراءة نص واضح من صفحات ملف PDF.",
                    )

            if service == "translate":
                full_pdf_text = clean_pdf_text_for_translation(page_texts)
                max_translation_chars = MAX_AI_INPUT_CHARS - len(user_instructions)
                if len(full_pdf_text) > max_translation_chars:
                    raise HTTPException(
                        status_code=413,
                        detail="النص المستخرج يتجاوز الحد المدعوم للترجمة. يرجى رفع ملف أقصر.",
                    )
                selected_pdf_text = full_pdf_text
            else:
                selected_pdf_text = select_pdf_text(
                    page_texts,
                    pdf_budget,
                    include_page_headers=True,
                )
            combined_text = (
                selected_pdf_text
                if service == "translate"
                else f"{PDF_SOURCE_LABEL}{selected_pdf_text}"
            )
            request_text = merge_ai_context(service, combined_text, context)
            result = generate_task_result(
                service,
                request_text,
                quiz_mode,
                question_count=20,
                task_instructions=user_instructions,
                previous_questions=(
                    parsed_previous_questions
                    if service == "quiz" and quiz_mode == "interactive"
                    else None
                ),
                fallback_callback=mark_fallback,
            )
        except AIConfigurationError as exc:
            raise HTTPException(
                status_code=503,
                detail="الخدمة غير متاحة مؤقتًا. يرجى المحاولة لاحقًا.",
            ) from exc
        except AIRateLimitError as exc:
            logger.warning("AI provider rate limit reached: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="الخدمة مشغولة حالياً. يرجى المحاولة لاحقاً.",
            ) from exc
        except AIEmptyResponseError as exc:
            logger.error("AI provider returned an empty response")
            raise HTTPException(
                status_code=502,
                detail="لم تُرجع خدمة الذكاء الاصطناعي إجابة. يرجى المحاولة مجدداً.",
            ) from exc
        except AIProviderAPIError as exc:
            logger.exception("AI provider API request failed: %s", exc)
            raise HTTPException(
                status_code=502,
                detail="تعذر الحصول على إجابة من خدمة الذكاء الاصطناعي.",
            ) from exc

        if service == "translate":
            result = clean_translation_response(result)
        response_data = {"result": result}
        if fallback_used:
            response_data["fallback_used"] = True
        if visual_reading_used:
            response_data["visual_reading_used"] = True
        if visual_reading_partial:
            response_data["visual_reading_partial"] = True
        return response_data

    if "text/event-stream" in request.headers.get("accept", ""):
        return stream_ai_task_response(run_task)
    return run_task(lambda: None)


@app.post("/api/images-to-pdf")
def images_to_pdf(files: list[UploadFile] = File(...)) -> Response:
    if not files:
        raise HTTPException(status_code=400, detail="يرجى إرفاق صورة واحدة على الأقل.")

    if any(not file.content_type or not file.content_type.startswith("image/") for file in files):
        raise HTTPException(status_code=400, detail="يُرجى رفع ملفات صور فقط.")

    image_contents = [file.file.read() for file in files]
    if any(not content for content in image_contents):
        raise HTTPException(status_code=400, detail="لا يمكن تحويل صورة فارغة.")

    try:
        pdf_content = img2pdf.convert(*image_contents)
    except (img2pdf.ImageOpenError, img2pdf.AlphaChannelError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="تعذر تحويل إحدى الصور. تحقق من أن الصور سليمة ومدعومة.",
        ) from exc

    return Response(
        content=pdf_content,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="images.pdf"'},
    )