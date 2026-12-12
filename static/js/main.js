"use strict";

let selectedService = null;
let selectedServiceCard = null;
let selectedQuizMode = null;
let selectedFile = null;
let copyFeedbackTimeout = null;
let lastAiResponse = "";
let currentMindMap = null;
const interactiveQuizQuestionCount = 10;
const comprehensiveQuizQuestionCount = 20;
let interactiveQuizQuestionNumber = 0;
let interactiveQuizRunning = false;
let interactiveQuizNextRequestQueued = false;
let interactiveQuizQuestions = [];
let translationNextRequestQueued = false;
let translationContinuationOffset = 0;
let translationText = "";
let translationFullResult = "";
let translationPreviousTail = "";

const now = new Date();
const todayDate = [
    now.getFullYear(),
    String(now.getMonth() + 1).padStart(2, "0"),
    String(now.getDate()).padStart(2, "0")
].join("-");
const lastVisitDate = localStorage.getItem("lastVisitDate");
let currentLimit = lastVisitDate === todayDate
    ? Number.parseInt(localStorage.getItem("dailyLimit"), 10)
    : 20;
if (!Number.isFinite(currentLimit)) {
    currentLimit = 20;
}
currentLimit = Math.max(0, Math.min(20, currentLimit));
localStorage.setItem("dailyLimit", String(currentLimit));
localStorage.setItem("lastVisitDate", todayDate);

const limitNumber = document.getElementById("limit-number");
const dailyLimitCounter = document.getElementById("daily-limit-counter");

if (limitNumber) {
    limitNumber.innerText = currentLimit;
}
if (dailyLimitCounter) {
    dailyLimitCounter.setAttribute("aria-label", `الحد اليومي: ${currentLimit} من 20`);
}

const serviceCards = document.querySelectorAll(".service-card");
const sidebar = document.getElementById("sidebar");
const sidebarOverlay = document.getElementById("sidebarOverlay");
const openSidebarButton = document.getElementById("openSidebar");
const closeSidebarButton = document.getElementById("closeSidebar");
const composerForm = document.getElementById("composerForm");
const promptInput = document.getElementById("promptInput");
const fileInput = document.getElementById("fileInput");
const attachButton = document.getElementById("attachButton");
const fileName = document.getElementById("fileName");
const composerStatus = document.getElementById("composerStatus");
const submitButton = composerForm.querySelector('button[type="submit"]');
const aiResult = document.getElementById("aiResult");
const aiResultService = document.getElementById("aiResultService");
const aiResultContent = document.getElementById("result-box");
const aiResultActions = document.getElementById("aiResultActions");
const resultLoading = document.getElementById("resultLoading");
const copyResultButton = document.getElementById("copyResultButton");
const copyFeedback = document.getElementById("copyFeedback");
const downloadResultButton = document.getElementById("downloadResultButton");
const downloadPdfButton = document.getElementById("downloadPdfButton");
const historyModal = document.getElementById("historyModal");
const historyList = document.getElementById("historyList");
const aboutModal = document.getElementById("aboutModal");
const quizModeModal = document.getElementById("quizModeModal");
const textTaskModal = document.getElementById("textTaskModal");

function updateDailyLimit() {
    if (limitNumber) {
        limitNumber.innerText = currentLimit;
    }
    if (dailyLimitCounter) {
        dailyLimitCounter.setAttribute("aria-label", `الحد اليومي: ${currentLimit} من 20`);
    }
    localStorage.setItem("dailyLimit", String(currentLimit));
}

function mergeTranslationChunks(previous, current) {
    const cleanPrevious = previous.trim();
    const cleanCurrent = current.trim();
    if (!cleanPrevious) {
        return cleanCurrent;
    }
    if (!cleanCurrent) {
        return cleanPrevious;
    }

    const normalizedPrevious = cleanPrevious.toLocaleLowerCase();
    const normalizedCurrent = cleanCurrent.toLocaleLowerCase();
    if (normalizedCurrent === normalizedPrevious) {
        return cleanPrevious;
    }

    const maximumOverlap = Math.min(
        cleanPrevious.length,
        cleanCurrent.length,
        600,
    );
    for (let length = maximumOverlap; length >= 20; length--) {
        const suffix = normalizedPrevious.slice(-length);
        const prefix = normalizedCurrent.slice(0, length);
        if (suffix === prefix) {
            return `${cleanPrevious}\n${cleanCurrent.slice(length).trim()}`;
        }
    }

    return `${cleanPrevious}\n${cleanCurrent}`;
}

async function readTaskResponse(response) {
    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("text/event-stream")) {
        try {
            return await response.json();
        } catch {
            throw new Error("تعذر قراءة رد الخادم.");
        }
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop();

        for (const block of blocks) {
            let eventName = "message";
            const dataLines = [];
            for (const line of block.split(/\r?\n/)) {
                if (line.startsWith("event:")) {
                    eventName = line.slice(6).trim();
                } else if (line.startsWith("data:")) {
                    dataLines.push(line.slice(5).trim());
                }
            }

            if (!dataLines.length) {
                continue;
            }

            let eventData;
            try {
                eventData = JSON.parse(dataLines.join("\n"));
            } catch {
                throw new Error("تعذر قراءة رد الخادم.");
            }
            if (eventName === "fallback") {
                composerStatus.textContent =
                    "نعتذر، نواجه ضغطًا مؤقتًا. جارٍ معالجة طلبك، يرجى الانتظار قليلًا.";
            } else if (eventName === "error") {
                throw new Error(eventData.detail || "تعذر إكمال المهمة.");
            } else if (eventName === "result") {
                return eventData;
            }
        }

        if (done) {
            break;
        }
    }

    throw new Error("تعذر قراءة رد الخادم.");
}

function updatePromptPlaceholder() {
    if (selectedService === "pdf") {
        promptInput.placeholder = "أرفق صورة واحدة أو أكثر لإنشاء PDF...";
    } else if (selectedService === "mindmap") {
        promptInput.placeholder = "اكتب اسم الموضوع لإنشاء مخطط ذهني...";
    } else if (selectedService === "translate") {
        promptInput.placeholder = "الصق النص العربي أو ارفع PDF لترجمته إلى الإنجليزية...";
    } else if (selectedService === "correct") {
        promptInput.placeholder = "الصق النص أو ارفع PDF لتصحيحه لغوياً...";
    } else if (selectedService === "summarize") {
        promptInput.placeholder = "الصق النص أو ارفع PDF لتلخيصه في نقاط أو فقرة...";
    } else if (selectedFile) {
        promptInput.placeholder =
            "اكتب المطلوب من ملف PDF، مثل: لخّصه على شكل نقاط...";
    } else {
        promptInput.placeholder =
            "اكتب طلبك أو الصق النص/الموضوع. مثال: لخّص في نقاط: [النص]...";
    }
}

function cleanJsonResponse(response) {
    const cleanedResponse = response.replace(/^\uFEFF/, "").trim();
    const candidates = [];

    for (
        let start = cleanedResponse.indexOf("{");
        start !== -1;
        start = cleanedResponse.indexOf("{", start + 1)
    ) {
        let depth = 0;
        let inString = false;
        let escaped = false;

        for (let index = start; index < cleanedResponse.length; index++) {
            const character = cleanedResponse[index];
            if (inString) {
                if (escaped) {
                    escaped = false;
                } else if (character === "\\") {
                    escaped = true;
                } else if (character === "\"") {
                    inString = false;
                }
                continue;
            }

            if (character === "\"") {
                inString = true;
            } else if (character === "{") {
                depth++;
            } else if (character === "}") {
                depth--;
                if (depth === 0) {
                    const candidate = cleanedResponse.slice(start, index + 1);
                    try {
                        JSON.parse(candidate);
                        candidates.push(candidate);
                    } catch {
                        // Keep searching in case the response contains an invalid wrapper.
                    }
                    break;
                }
            }
        }
    }

    if (candidates.length === 0) {
        return cleanedResponse;
    }

    return candidates.reduce((largest, candidate) =>
        candidate.length > largest.length ? candidate : largest
    );
}

function sanitizeJsonArray(responseText) {
    const trimmedResponse = responseText.trim();
    const start = trimmedResponse.startsWith("[")
        ? 0
        : trimmedResponse.indexOf("[");
    if (start === -1) {
        return trimmedResponse;
    }

    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let index = start; index < trimmedResponse.length; index++) {
        const character = trimmedResponse[index];
        if (inString) {
            if (escaped) {
                escaped = false;
            } else if (character === "\\") {
                escaped = true;
            } else if (character === "\"") {
                inString = false;
            }
            continue;
        }

        if (character === "\"") {
            inString = true;
        } else if (character === "[") {
            depth++;
        } else if (character === "]") {
            depth--;
            if (depth === 0) {
                return trimmedResponse.slice(start, index + 1).trim();
            }
        }
    }

    throw new Error("لم يتم العثور على نهاية مصفوفة الأسئلة.");
}

function parseQuizResponse(response) {
    let quiz;
    try {
        quiz = JSON.parse(cleanJsonResponse(response));
    } catch {
        throw new Error("تعذر قراءة السؤال. يرجى المحاولة مجدداً.");
    }

    if (
        quiz &&
        typeof quiz === "object" &&
        !Array.isArray(quiz) &&
        typeof quiz.needs_source === "string"
    ) {
        throw new Error(quiz.needs_source);
    }

    if (
        quiz &&
        typeof quiz === "object" &&
        !Array.isArray(quiz) &&
        typeof quiz.out_of_scope === "string"
    ) {
        throw new Error(quiz.out_of_scope);
    }

    const expectedKeys = ["question", "options", "correct_answer"];
    if (
        !quiz ||
        typeof quiz !== "object" ||
        Array.isArray(quiz) ||
        Object.keys(quiz).length !== expectedKeys.length ||
        expectedKeys.some((key) => !Object.hasOwn(quiz, key)) ||
        typeof quiz.question !== "string" ||
        !quiz.question.trim() ||
        !Array.isArray(quiz.options) ||
        quiz.options.length !== 4 ||
        quiz.options.some((option) => typeof option !== "string" || !option.trim()) ||
        typeof quiz.correct_answer !== "string" ||
        !quiz.options.includes(quiz.correct_answer)
    ) {
        throw new Error("صيغة السؤال غير صالحة. يرجى المحاولة مجدداً.");
    }

    return quiz;
}

function normalizeQuizQuestion(question) {
    return question
        .normalize("NFKC")
        .toLocaleLowerCase("ar")
        .replace(/[\p{M}\p{P}\p{S}\s]/gu, "");
}

function parseComprehensiveQuizResponse(responseText, expectedCount) {
    let questions;
    try {
        const sanitizedResponse = sanitizeJsonArray(responseText);
        questions = JSON.parse(sanitizedResponse);
    } catch (error) {
        console.error("RAW AI RESPONSE:", responseText);
        console.error("تعذر تحليل JSON الخاص بقائمة الأسئلة:", error);
        throw new Error("تعذر قراءة الأسئلة. يرجى المحاولة مجدداً.");
    }

    if (
        questions &&
        typeof questions === "object" &&
        !Array.isArray(questions) &&
        typeof questions.needs_source === "string"
    ) {
        throw new Error(questions.needs_source);
    }
    if (
        questions &&
        typeof questions === "object" &&
        !Array.isArray(questions) &&
        typeof questions.out_of_scope === "string"
    ) {
        throw new Error(questions.out_of_scope);
    }
    if (!Array.isArray(questions)) {
        throw new Error("صيغة الأسئلة غير صالحة. يرجى المحاولة مجدداً.");
    }

    const validQuestions = [];
    questions.forEach((question) => {
        try {
            const expectedKeys = ["question", "options", "correct_answer"];
            if (
                !question ||
                typeof question !== "object" ||
                Array.isArray(question) ||
                Object.keys(question).length !== expectedKeys.length ||
                expectedKeys.some((key) => !Object.hasOwn(question, key)) ||
                typeof question.question !== "string" ||
                !question.question.trim() ||
                !Array.isArray(question.options) ||
                question.options.length !== 4 ||
                question.options.some((option) => typeof option !== "string" || !option.trim()) ||
                typeof question.correct_answer !== "string" ||
                !question.options.includes(question.correct_answer)
            ) {
                throw new Error("إحدى الأسئلة لا تطابق الصيغة المطلوبة.");
            }
            validQuestions.push(question);
        } catch (error) {
            console.error("تم تجاهل سؤال غير صالح:", error, question);
        }
    });

    if (validQuestions.length === 0) {
        throw new Error("لم يتضمن الرد أي أسئلة صالحة. يرجى المحاولة مجدداً.");
    }
    if (validQuestions.length !== expectedCount) {
        console.warn(
            `توقعنا ${expectedCount} أسئلة صالحة، وتم العثور على ${validQuestions.length}.`
        );
    }

    return validQuestions;
}

function renderComprehensiveQuiz(questions) {
    aiResultContent.replaceChildren();

    const quizList = document.createElement("div");
    quizList.className = "comprehensive-quiz";

    questions.forEach((question, index) => {
        const questionCard = document.createElement("article");
        questionCard.className = "comprehensive-question";

        const heading = document.createElement("h3");
        heading.textContent = `السؤال ${index + 1}: ${question.question}`;

        const options = document.createElement("ol");
        options.className = "comprehensive-options";
        question.options.forEach((option) => {
            const optionItem = document.createElement("li");
            optionItem.textContent = option;
            options.appendChild(optionItem);
        });

        questionCard.append(heading, options);
        quizList.appendChild(questionCard);
    });

    const answerKey = document.createElement("section");
    answerKey.className = "comprehensive-answer-key";

    const answerHeading = document.createElement("h3");
    answerHeading.textContent = "الإجابات الصحيحة";

    const answerList = document.createElement("ol");
    answerList.className = "comprehensive-answer-list";
    questions.forEach((question, index) => {
        const answer = document.createElement("li");
        answer.className = "comprehensive-answer";
        answer.textContent = `السؤال ${index + 1}: ${question.correct_answer}`;
        answerList.appendChild(answer);
    });

    answerKey.append(answerHeading, answerList);
    quizList.appendChild(answerKey);
    aiResultContent.appendChild(quizList);
}

function renderInteractiveQuiz(quiz) {
    aiResultContent.replaceChildren();

    const progress = document.createElement("p");
    progress.className = "quiz-progress";
    progress.textContent =
        `السؤال ${interactiveQuizQuestionNumber} من ${interactiveQuizQuestionCount}`;
    aiResultContent.appendChild(progress);

    const question = document.createElement("p");
    question.className = "quiz-question";
    question.textContent = quiz.question;
    aiResultContent.appendChild(question);

    const optionsContainer = document.createElement("div");
    optionsContainer.className = "quiz-options";
    optionsContainer.setAttribute("role", "group");
    optionsContainer.setAttribute("aria-label", "خيارات الإجابة");

    const feedback = document.createElement("p");
    feedback.className = "quiz-feedback";
    feedback.setAttribute("role", "status");
    feedback.setAttribute("aria-live", "polite");

    let answerSelected = false;
    const optionButtons = quiz.options.map((option) => {
        const button = document.createElement("button");
        button.className = "quiz-option";
        button.type = "button";
        button.textContent = option;
        button.addEventListener("click", () => {
            if (answerSelected) {
                return;
            }
            answerSelected = true;

            optionButtons.forEach((optionButton) => {
                optionButton.disabled = true;
                if (optionButton.textContent === quiz.correct_answer) {
                    optionButton.classList.add("is-correct");
                }
            });

            if (option === quiz.correct_answer) {
                feedback.classList.add("is-correct");
                feedback.textContent = "إجابة صحيحة!";
            } else {
                button.classList.add("is-incorrect");
                feedback.classList.add("is-incorrect");
                feedback.textContent =
                    `إجابة خاطئة، الإجابة الصحيحة هي: ${quiz.correct_answer}`;
            }

            if (interactiveQuizQuestionNumber >= interactiveQuizQuestionCount) {
                const completionMessage = document.createElement("p");
                completionMessage.className = "quiz-limit-message";
                completionMessage.textContent = "اكتمل الاختبار!";
                aiResultContent.appendChild(completionMessage);
                interactiveQuizRunning = false;
            } else if (currentLimit <= 0) {
                const limitMessage = document.createElement("p");
                limitMessage.className = "quiz-limit-message";
                limitMessage.textContent =
                    "لقد استنفدت الحد اليومي، لا يمكنك إكمال الاختبار";
                aiResultContent.appendChild(limitMessage);
                composerStatus.textContent =
                    "لقد استنفدت الحد اليومي، لا يمكنك إكمال الاختبار";
            } else {
                const nextQuestionButton = document.createElement("button");
                nextQuestionButton.className = "quiz-next-button";
                nextQuestionButton.type = "button";
                nextQuestionButton.textContent = "السؤال التالي";
                nextQuestionButton.addEventListener("click", () => {
                    if (currentLimit <= 0) {
                        composerStatus.textContent =
                            "لقد استنفدت الحد اليومي، لا يمكنك إكمال الاختبار";
                        return;
                    }
                    interactiveQuizNextRequestQueued = true;
                    composerForm.requestSubmit();
                });
                aiResultContent.appendChild(nextQuestionButton);
            }
        });
        optionsContainer.appendChild(button);
        return button;
    });

    aiResultContent.append(optionsContainer, feedback);
}

function renderMindMapEditor(mindMap) {
    currentMindMap = {
        title: mindMap.title,
        branches: mindMap.branches.map((branch) => ({
            title: branch.title,
            points: [...branch.points]
        })),
        takeaways: [...mindMap.takeaways]
    };

    const editor = document.createElement("section");
    editor.className = "mindmap-editor";

    const rootNode = document.createElement("div");
    rootNode.className = "mindmap-root-node";
    const rootLabel = document.createElement("span");
    rootLabel.className = "mindmap-root-label";
    rootLabel.textContent = "الموضوع الرئيسي";
    const rootInput = document.createElement("input");
    rootInput.className = "mindmap-root-input";
    rootInput.type = "text";
    rootInput.maxLength = 120;
    rootInput.value = currentMindMap.title;
    rootInput.setAttribute("aria-label", "عنوان المخطط الذهني");
    rootInput.setAttribute("dir", "auto");
    rootInput.addEventListener("input", () => {
        currentMindMap.title = rootInput.value;
    });
    rootNode.append(rootLabel, rootInput);

    const branchGrid = document.createElement("div");
    branchGrid.className = "mindmap-branches";

    const renderBranches = () => {
        branchGrid.replaceChildren();
        currentMindMap.branches.forEach((branch, branchIndex) => {
            const branchCard = document.createElement("article");
            branchCard.className = `mindmap-branch mindmap-branch-${branchIndex % 6}`;

            const branchHeading = document.createElement("div");
            branchHeading.className = "mindmap-branch-heading";
            const branchTitle = document.createElement("input");
            branchTitle.className = "mindmap-branch-title";
            branchTitle.type = "text";
            branchTitle.maxLength = 80;
            branchTitle.value = branch.title;
            branchTitle.setAttribute("aria-label", `عنوان الفرع ${branchIndex + 1}`);
            branchTitle.setAttribute("dir", "auto");
            branchTitle.addEventListener("input", () => {
                currentMindMap.branches[branchIndex].title = branchTitle.value;
            });

            const removeBranch = document.createElement("button");
            removeBranch.className = "mindmap-icon-button";
            removeBranch.type = "button";
            removeBranch.textContent = "×";
            removeBranch.disabled = currentMindMap.branches.length <= 1;
            removeBranch.setAttribute("aria-label", `حذف الفرع ${branchIndex + 1}`);
            removeBranch.addEventListener("click", () => {
                currentMindMap.branches.splice(branchIndex, 1);
                renderBranches();
                addBranch.disabled = currentMindMap.branches.length >= 6;
            });
            branchHeading.append(branchTitle, removeBranch);

            const pointsList = document.createElement("div");
            pointsList.className = "mindmap-points";
            branch.points.forEach((point, pointIndex) => {
                const pointRow = document.createElement("div");
                pointRow.className = "mindmap-point";
                const bullet = document.createElement("span");
                bullet.className = "mindmap-point-bullet";
                bullet.textContent = "•";
                const pointInput = document.createElement("input");
                pointInput.type = "text";
                pointInput.maxLength = 140;
                pointInput.value = point;
                pointInput.setAttribute(
                    "aria-label",
                    `النقطة ${pointIndex + 1} في الفرع ${branchIndex + 1}`
                );
                pointInput.setAttribute("dir", "auto");
                pointInput.addEventListener("input", () => {
                    currentMindMap.branches[branchIndex].points[pointIndex] =
                        pointInput.value;
                });
                const removePoint = document.createElement("button");
                removePoint.className = "mindmap-icon-button mindmap-point-remove";
                removePoint.type = "button";
                removePoint.textContent = "×";
                removePoint.setAttribute(
                    "aria-label",
                    `حذف النقطة ${pointIndex + 1}`
                );
                removePoint.addEventListener("click", () => {
                    currentMindMap.branches[branchIndex].points.splice(pointIndex, 1);
                    renderBranches();
                });
                pointRow.append(bullet, pointInput, removePoint);
                pointsList.appendChild(pointRow);
            });

            const addPoint = document.createElement("button");
            addPoint.className = "mindmap-add-point";
            addPoint.type = "button";
            addPoint.textContent = "+ إضافة نقطة";
            addPoint.disabled = branch.points.length >= 4;
            addPoint.addEventListener("click", () => {
                currentMindMap.branches[branchIndex].points.push("");
                renderBranches();
            });

            branchCard.append(branchHeading, pointsList, addPoint);
            branchGrid.appendChild(branchCard);
        });
    };
    renderBranches();

    const addBranch = document.createElement("button");
    addBranch.className = "mindmap-add-branch";
    addBranch.type = "button";
    addBranch.textContent = "+ إضافة فرع";
    addBranch.disabled = currentMindMap.branches.length >= 6;
    addBranch.addEventListener("click", () => {
        currentMindMap.branches.push({ title: "فرع جديد", points: [] });
        renderBranches();
        addBranch.disabled = currentMindMap.branches.length >= 6;
    });

    const takeaways = document.createElement("section");
    takeaways.className = "mindmap-takeaways";
    const takeawaysTitle = document.createElement("h3");
    takeawaysTitle.textContent = "خلاصة سريعة";
    const takeawaysList = document.createElement("ul");
    currentMindMap.takeaways.forEach((point) => {
        const item = document.createElement("li");
        item.textContent = point;
        takeawaysList.appendChild(item);
    });
    takeaways.append(takeawaysTitle, takeawaysList);

    editor.append(rootNode, branchGrid, addBranch, takeaways);
    aiResultContent.replaceChildren(editor);
}

copyResultButton.addEventListener("click", async () => {
    try {
        const textToCopy = selectedService === "translate"
            && translationFullResult
            ? translationFullResult
            : aiResultContent.textContent;
        await navigator.clipboard.writeText(textToCopy);
        copyFeedback.textContent = "تم النسخ";
        window.clearTimeout(copyFeedbackTimeout);
        copyFeedbackTimeout = window.setTimeout(() => {
            copyFeedback.textContent = "";
        }, 1800);
    } catch (error) {
        composerStatus.textContent = "تعذر نسخ النتيجة إلى الحافظة.";
    }
});

downloadResultButton.addEventListener("click", () => {
    const resultText = selectedService === "translate"
        && translationFullResult
        ? translationFullResult
        : aiResultContent.textContent;
    const resultBlob = new Blob([resultText], {
        type: "text/plain;charset=utf-8"
    });
    const downloadUrl = URL.createObjectURL(resultBlob);
    const downloadLink = document.createElement("a");
    downloadLink.href = downloadUrl;
    downloadLink.download = "digital-ai-result.txt";
    document.body.appendChild(downloadLink);
    downloadLink.click();
    downloadLink.remove();
    window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
});

downloadPdfButton.addEventListener("click", async () => {
    const isMindMap = selectedService === "mindmap" && currentMindMap;
    const text = isMindMap ? "" : aiResultContent.innerText.trim();
    if (!isMindMap && !text) {
        composerStatus.textContent = "لا توجد نتيجة لتحويلها إلى PDF.";
        return;
    }

    downloadPdfButton.disabled = true;
    composerStatus.textContent = "جارٍ إنشاء ملف PDF...";
    try {
        const response = await fetch(
            isMindMap ? "/api/mindmap/pdf" : "/api/generate-pdf",
            {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(isMindMap ? currentMindMap : { text })
            }
        );
        if (!response.ok) {
            let errorMessage = "تعذر إنشاء ملف PDF. يرجى المحاولة مجدداً.";
            try {
                const errorResponse = await response.json();
                if (typeof errorResponse.detail === "string") {
                    errorMessage = errorResponse.detail;
                }
            } catch (error) {
                console.error("Failed to read PDF generation error response:", error);
            }
            throw new Error(errorMessage);
        }

        const pdfBlob = await response.blob();
        const downloadUrl = URL.createObjectURL(pdfBlob);
        const downloadLink = document.createElement("a");
        downloadLink.href = downloadUrl;
        downloadLink.download = isMindMap
            ? "Digital-AI-Mind-Map.pdf"
            : "Digital-AI-Result.pdf";
        document.body.appendChild(downloadLink);
        downloadLink.click();
        downloadLink.remove();
        window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
        composerStatus.textContent = "تم تنزيل ملف PDF.";
    } catch (error) {
        console.error("Failed to generate PDF:", error);
        composerStatus.textContent = error.message || "تعذر إنشاء ملف PDF.";
    } finally {
        downloadPdfButton.disabled = false;
    }
});

function saveRequestToHistory(request) {
    const storedHistory = localStorage.getItem("digitalAIRequestHistory");
    const history = storedHistory ? JSON.parse(storedHistory) : [];
    if (!Array.isArray(history) || history.some((entry) => typeof entry !== "string")) {
        throw new Error("سجل البحث المحفوظ غير صالح.");
    }

    history.unshift(request);
    localStorage.setItem("digitalAIRequestHistory", JSON.stringify(history.slice(0, 5)));
}

function showHistory() {
    const storedHistory = localStorage.getItem("digitalAIRequestHistory");
    let history = [];
    if (storedHistory) {
        history = JSON.parse(storedHistory);
        if (!Array.isArray(history) || history.some((entry) => typeof entry !== "string")) {
            throw new Error("سجل البحث المحفوظ غير صالح.");
        }
    }

    historyList.replaceChildren();
    if (history.length === 0) {
        const emptyMessage = document.createElement("li");
        emptyMessage.className = "history-empty";
        emptyMessage.textContent = "لا توجد طلبات محفوظة بعد.";
        historyList.appendChild(emptyMessage);
    } else {
        history.slice(0, 5).forEach((request) => {
            const item = document.createElement("li");
            const button = document.createElement("button");
            button.className = "history-entry";
            button.type = "button";
            button.textContent = request;
            button.dataset.request = getHistoryRequestText(request);
            item.appendChild(button);
            historyList.appendChild(item);
        });
    }
    historyModal.showModal();
}

function getHistoryRequestText(request) {
    const serviceName = Array.from(serviceCards)
        .map((card) => card.querySelector(".service-title").textContent)
        .find((name) => request.startsWith(`${name}: `));
    return serviceName ? request.slice(serviceName.length + 2) : request;
}

function setSidebarOpen(isOpen) {
    document.body.classList.toggle("sidebar-open", isOpen);
    sidebar.setAttribute("aria-hidden", String(!isOpen));
    sidebarOverlay.setAttribute("aria-hidden", String(!isOpen));
    openSidebarButton.setAttribute("aria-expanded", String(isOpen));

    if (isOpen) {
        closeSidebarButton.focus();
    } else {
        openSidebarButton.focus();
    }
}

openSidebarButton.addEventListener("click", () => setSidebarOpen(true));
closeSidebarButton.addEventListener("click", () => setSidebarOpen(false));
sidebarOverlay.addEventListener("click", () => setSidebarOpen(false));

document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && document.body.classList.contains("sidebar-open")) {
        setSidebarOpen(false);
    }
});

historyList.addEventListener("click", (event) => {
    const entry = event.target.closest(".history-entry");
    if (!entry) {
        return;
    }

    promptInput.value = entry.dataset.request;
    promptInput.dispatchEvent(new Event("input", { bubbles: true }));
    historyModal.close();
    promptInput.focus();
});

serviceCards.forEach((card) => {
    card.addEventListener("click", () => {
        serviceCards.forEach((serviceCard) => {
            serviceCard.classList.remove("active");
            serviceCard.setAttribute("aria-pressed", "false");
        });

        card.classList.add("active");
        card.setAttribute("aria-pressed", "true");
        selectedService = card.dataset.service;
        selectedServiceCard = card.dataset.service;
        selectedQuizMode = null;
        interactiveQuizQuestionNumber = 0;
        interactiveQuizRunning = false;
        interactiveQuizNextRequestQueued = false;
        interactiveQuizQuestions = [];
        translationNextRequestQueued = false;
        translationContinuationOffset = 0;
        translationText = "";
        translationFullResult = "";
        translationPreviousTail = "";
        if (selectedService === "quiz" || selectedService === "mindmap") {
            lastAiResponse = "";
        }
        currentMindMap = null;
        const isPdfService = selectedService === "pdf";
        fileInput.value = "";
        selectedFile = null;
        fileInput.multiple = isPdfService;
        fileInput.accept = isPdfService ? "image/*" : ".pdf,application/pdf";
        fileInput.disabled = selectedService === "mindmap";
        attachButton.disabled = false;
        attachButton.setAttribute(
            "aria-disabled",
            String(selectedService === "mindmap")
        );
        attachButton.setAttribute(
            "aria-label",
            isPdfService
                ? "رفع صور لإنشاء PDF"
                : selectedService === "mindmap"
                    ? "رفع PDF غير مدعوم للمخططات الذهنية"
                    : "رفع ملف PDF"
        );
        updatePromptPlaceholder();
        fileName.textContent = "";
        composerStatus.textContent = "";
        composerStatus.classList.remove("is-loading");
        aiResult.hidden = true;
        aiResultService.textContent = "";
        aiResultContent.textContent = "";
        copyResultButton.hidden = selectedService === "mindmap";
        downloadResultButton.hidden = selectedService === "mindmap";
        downloadPdfButton.hidden = false;

        if (selectedService === "text-tools") {
            textTaskModal.showModal();
        } else if (selectedService === "quiz") {
            quizModeModal.showModal();
        }
    });
});

textTaskModal.querySelectorAll("[data-text-task]").forEach((button) => {
    button.addEventListener("click", () => {
        selectedService = button.dataset.textTask;
        updatePromptPlaceholder();
        textTaskModal.close();
        composerStatus.textContent = "";
    });
});

textTaskModal.addEventListener("close", () => {
    if (selectedService !== "text-tools") {
        return;
    }

    selectedService = null;
    selectedServiceCard = null;
    updatePromptPlaceholder();
    const textToolsCard = document.querySelector('.service-card[data-service="text-tools"]');
    textToolsCard.classList.remove("active");
    textToolsCard.setAttribute("aria-pressed", "false");
});

quizModeModal.querySelectorAll("[data-quiz-mode]").forEach((button) => {
    button.addEventListener("click", () => {
        selectedQuizMode = button.dataset.quizMode;
        quizModeModal.close();
        composerStatus.textContent = "";
    });
});

quizModeModal.addEventListener("close", () => {
    if (selectedService !== "quiz" || selectedQuizMode) {
        return;
    }

    selectedService = null;
    selectedServiceCard = null;
    updatePromptPlaceholder();
    const quizCard = document.querySelector('.service-card[data-service="quiz"]');
    quizCard.classList.remove("active");
    quizCard.setAttribute("aria-pressed", "false");
});

attachButton.addEventListener("click", (event) => {
    event.preventDefault();
    if (selectedService === "mindmap") {
        composerStatus.textContent =
            "رفع PDF غير مدعوم لإنشاء المخطط الذهني. اكتب اسم الموضوع فقط.";
        return;
    }
    if (!fileInput.disabled) {
        fileInput.click();
    }
});

fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files);
    selectedFile = files[0] || null;
    fileName.textContent = files.length > 1
        ? `${files.length} صور محددة`
        : (files[0]
            ? (selectedService === "pdf" ? files[0].name : `${files[0].name} — المصدر`)
            : "");
    updatePromptPlaceholder();
    composerStatus.textContent = "";
});

promptInput.addEventListener("input", () => {
    promptInput.style.height = "auto";
    promptInput.style.height = `${Math.min(promptInput.scrollHeight, 120)}px`;
    composerStatus.textContent = "";
});

composerForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!selectedService) {
        composerStatus.textContent = "يرجى اختيار خدمة أولاً.";
        return;
    }

    if (composerForm.getAttribute("aria-busy") === "true") {
        return;
    }

    if (selectedService === "quiz" && !selectedQuizMode) {
        quizModeModal.showModal();
        return;
    }
    if (selectedService === "text-tools") {
        textTaskModal.showModal();
        return;
    }

    const isInteractiveQuiz =
        selectedService === "quiz" && selectedQuizMode === "interactive";
    const isMindMap = selectedService === "mindmap";
    const isTextQuiz =
        selectedService === "quiz" && selectedQuizMode === "text";
    const isNextQuizRequest = interactiveQuizNextRequestQueued;
    const isNextTranslationRequest = translationNextRequestQueued;
    translationNextRequestQueued = false;
    interactiveQuizNextRequestQueued = false;
    if (
        isInteractiveQuiz &&
        interactiveQuizRunning &&
        interactiveQuizQuestionNumber > 0 &&
        !isNextQuizRequest
    ) {
        composerStatus.textContent = "استخدم زر «السؤال التالي» للانتقال إلى السؤال الجديد.";
        return;
    }

    if (selectedService === "pdf") {
        const images = Array.from(fileInput.files);
        if (images.length === 0) {
            composerStatus.textContent = "يرجى إرفاق صورة واحدة على الأقل لإنشاء PDF.";
            return;
        }

        const selectedCard = document.querySelector(`.service-card[data-service="${selectedService}"]`);
        const request = `${selectedCard.querySelector(".service-title").textContent}: ${images.map((image) => image.name).join("، ")}`;
        try {
            saveRequestToHistory(request);
        } catch (error) {
            composerStatus.textContent = error.message || "تعذر حفظ الطلب في سجل البحث.";
            return;
        }

        const formData = new FormData();
        images.forEach((image) => formData.append("files", image));
        submitButton.disabled = true;
        composerStatus.textContent = "جارٍ إنشاء ملف PDF...";

        try {
            const response = await fetch("/api/images-to-pdf", {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                let message = "تعذر إنشاء ملف PDF.";
                const contentType = response.headers.get("content-type") || "";
                if (contentType.includes("application/json")) {
                    const error = await response.json();
                    message = error.detail || message;
                }
                throw new Error(message);
            }

            const pdfBlob = await response.blob();
            const downloadUrl = URL.createObjectURL(pdfBlob);
            const downloadLink = document.createElement("a");
            downloadLink.href = downloadUrl;
            downloadLink.download = "images.pdf";
            document.body.appendChild(downloadLink);
            downloadLink.click();
            downloadLink.remove();
            window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
            composerStatus.textContent = "تم إنشاء ملف PDF وتنزيله.";
        } catch (error) {
            composerStatus.textContent = error.message || "حدث خطأ أثناء إنشاء ملف PDF.";
        } finally {
            submitButton.disabled = false;
        }
        return;
    }

    const text = isNextTranslationRequest
        ? translationText
        : promptInput.value.trim();
    const pdfFile = selectedService !== "pdf" ? selectedFile : null;
    if (!text && !pdfFile) {
        composerStatus.textContent = "يرجى كتابة النص أو السؤال الذي تريد معالجته.";
        promptInput.focus();
        return;
    }

    const selectedCardService = selectedServiceCard;
    const requestedService = isTextQuiz ? "quiz_comprehensive" : selectedService;
    const requestedQuizMode = isInteractiveQuiz ? "interactive" : null;
    const isComprehensiveQuiz = isTextQuiz;
    const selectedCard = document.querySelector(
        `.service-card[data-service="${selectedCardService}"]`
    );
    const serviceName = selectedCardService === "text-tools"
        ? (selectedService === "translate" ? "الترجمة" : "التصحيح اللغوي")
        : selectedCard.querySelector(".service-title").textContent;
    const usesConversationContext = requestedService === "ideas";
    if (!isMindMap && currentLimit <= 0) {
        composerStatus.textContent = isInteractiveQuiz
            ? "لقد استنفدت الحد اليومي، لا يمكنك إكمال الاختبار"
            : "لقد وصلت للحد الأقصى";
        return;
    }

    try {
        saveRequestToHistory(`${serviceName}: ${text || selectedFile.name}`);
    } catch (error) {
        composerStatus.textContent = error.message || "تعذر حفظ الطلب في سجل البحث.";
        return;
    }

    if (isInteractiveQuiz && !interactiveQuizRunning) {
        interactiveQuizQuestionNumber = 0;
        interactiveQuizQuestions = [];
        lastAiResponse = "";
        interactiveQuizRunning = true;
    }

    aiResult.hidden = false;
    aiResultService.textContent = serviceName;
    aiResultContent.replaceChildren();
    aiResultContent.hidden = true;
    aiResultActions.hidden = true;
    resultLoading.hidden = false;
    copyFeedback.textContent = "";
    composerStatus.textContent = "جارٍ التفكير...";
    composerStatus.classList.remove("is-loading");
    composerForm.setAttribute("aria-busy", "true");
    composerForm.classList.add("is-loading");
    submitButton.disabled = true;
    promptInput.disabled = true;
    serviceCards.forEach((card) => {
        card.disabled = true;
    });
    aiResult.scrollIntoView({ behavior: "smooth", block: "start" });

    try {
        let response;
        if (isNextTranslationRequest) {
            currentLimit--;
            updateDailyLimit();
        }
        if (!isMindMap && (isInteractiveQuiz || isComprehensiveQuiz)) {
            currentLimit--;
            updateDailyLimit();
        }
        if (isMindMap) {
            const formData = new FormData();
            formData.append("source_text", text);
            if (pdfFile) {
                formData.append("file", pdfFile);
            }
            response = await fetch("/api/mindmap", {
                method: "POST",
                body: formData
            });
        } else if (pdfFile) {
            const formData = new FormData();
            formData.append("service", requestedService);
            formData.append("text", text);
            formData.append("file", pdfFile);
            if (requestedService === "translate") {
                formData.append(
                    "translation_offset",
                    String(isNextTranslationRequest
                        ? translationContinuationOffset
                        : 0),
                );
                formData.append(
                    "translation_is_continuation",
                    String(isNextTranslationRequest),
                );
                if (isNextTranslationRequest) {
                    formData.append(
                        "translation_previous_tail",
                        translationPreviousTail,
                    );
                }
            }
            if (isInteractiveQuiz) {
                formData.append("quiz_mode", requestedQuizMode);
                formData.append(
                    "previous_questions",
                    JSON.stringify(interactiveQuizQuestions),
                );
            }
            if (usesConversationContext && lastAiResponse) {
                formData.append("context", lastAiResponse);
            }
            response = await fetch("/api/ai-task/upload", {
                method: "POST",
                headers: { "Accept": "text/event-stream" },
                body: formData
            });
        } else {
            const requestBody = { text, service: requestedService };
            if (isInteractiveQuiz) {
                requestBody.quiz_mode = requestedQuizMode;
                requestBody.previous_questions = interactiveQuizQuestions;
            }
            if (usesConversationContext && lastAiResponse) {
                requestBody.context = lastAiResponse;
            }
            response = await fetch("/api/ai-task", {
                method: "POST",
                headers: {
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(requestBody)
            });
        }

        const data = await readTaskResponse(response);

        if (!response.ok) {
            throw new Error(data.detail || "تعذر إكمال المهمة.");
        }
        if (isMindMap) {
            if (
                !data.mind_map ||
                typeof data.mind_map.title !== "string" ||
                !Array.isArray(data.mind_map.branches) ||
                !Array.isArray(data.mind_map.takeaways)
            ) {
                throw new Error("تعذر إنشاء المخطط الذهني. يرجى المحاولة مجدداً.");
            }
        } else if (typeof data.result !== "string" || !data.result.trim()) {
            throw new Error("لم تُرجع الخدمة نتيجة. يرجى المحاولة مجدداً.");
        }

        let quiz;
        let comprehensiveQuestions;
        let formattedResult;
        if (isMindMap) {
            currentMindMap = data.mind_map;
        } else if (isInteractiveQuiz) {
            quiz = parseQuizResponse(data.result);
            const normalizedQuestion = normalizeQuizQuestion(quiz.question);
            if (
                interactiveQuizQuestions.some(
                    (previousQuestion) =>
                        normalizeQuizQuestion(previousQuestion) === normalizedQuestion,
                )
            ) {
                throw new Error("تم اكتشاف سؤال مكرر. يرجى طلب السؤال التالي مجدداً.");
            }
        } else if (isComprehensiveQuiz) {
            comprehensiveQuestions = parseComprehensiveQuizResponse(
                data.result,
                comprehensiveQuizQuestionCount,
            );
        } else if (requestedService === "translate") {
            formattedResult = data.result.trim();
        } else {
            if (!window.marked || !window.DOMPurify) {
                throw new Error("تعذر تحميل مكتبة تنسيق النتيجة.");
            }
            formattedResult = window.DOMPurify.sanitize(window.marked.parse(data.result));
        }

        if (!isMindMap) {
            lastAiResponse = data.result.slice(0, 1000);
        }
        if (requestedService === "translate" && pdfFile) {
            if (!isNextTranslationRequest) {
                translationText = text;
                translationFullResult = "";
            }
            translationContinuationOffset = Number.isInteger(
                data.translation_offset,
            )
                ? data.translation_offset
                : 0;
            translationFullResult = mergeTranslationChunks(
                translationFullResult,
                formattedResult,
            );
            translationPreviousTail = translationFullResult
                .trim()
                .slice(-500);
        }
        if (
            !isMindMap &&
            !isInteractiveQuiz &&
            !isComprehensiveQuiz &&
            !isNextTranslationRequest
        ) {
            currentLimit--;
            updateDailyLimit();
        }
        if (isInteractiveQuiz) {
            interactiveQuizQuestionNumber++;
            interactiveQuizQuestions.push(quiz.question);
        }
        resultLoading.hidden = true;
        aiResultContent.hidden = false;
        aiResultActions.hidden = isInteractiveQuiz;
        copyResultButton.hidden = isMindMap;
        downloadResultButton.hidden = isMindMap;
        aiResultContent.dir = requestedService === "translate" ? "ltr" : "rtl";
        aiResultContent.classList.remove("is-plain-text");
        if (isMindMap) {
            renderMindMapEditor(currentMindMap);
        } else if (isInteractiveQuiz) {
            renderInteractiveQuiz(quiz);
        } else if (isComprehensiveQuiz) {
            renderComprehensiveQuiz(comprehensiveQuestions);
        } else if (requestedService === "translate") {
            aiResultContent.classList.add("is-plain-text");
            aiResultContent.textContent = pdfFile
                ? translationFullResult
                : formattedResult;
            if (pdfFile && data.translation_has_more) {
                const nextTranslationButton = document.createElement("button");
                nextTranslationButton.className = "quiz-next-button";
                nextTranslationButton.type = "button";
                nextTranslationButton.textContent = "ترجمة الجزء التالي";
                nextTranslationButton.addEventListener("click", () => {
                    if (currentLimit <= 0) {
                        composerStatus.textContent =
                            "لقد استنفدت الحد اليومي، لا يمكنك متابعة الترجمة";
                        return;
                    }
                    translationNextRequestQueued = true;
                    composerForm.requestSubmit();
                });
                aiResultContent.appendChild(document.createElement("br"));
                aiResultContent.appendChild(nextTranslationButton);
            } else if (pdfFile) {
                translationNextRequestQueued = false;
            }
        } else {
            aiResultContent.innerHTML = formattedResult;
        }
        let completionMessage = data.fallback_used === true
            ? "نعتذر، واجهنا ضغطًا مؤقتًا. تمت معالجة طلبك بنجاح."
            : "اكتملت المعالجة.";
        if (data.visual_reading_partial === true) {
            completionMessage += data.visual_reading_used === true
                ? " تمت قراءة بعض الصفحات بصريًا؛ قد تكون صفحات أخرى لم تُعالج."
                : " تعذرت قراءة بعض الصفحات المصورة.";
        } else if (data.visual_reading_used === true) {
            completionMessage += " تمت قراءة الصفحات المصورة بصريًا.";
        }
        composerStatus.textContent = completionMessage;
        aiResult.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
        if (isInteractiveQuiz) {
            interactiveQuizQuestionNumber = 0;
            interactiveQuizRunning = false;
            interactiveQuizQuestions = [];
        }
        aiResult.hidden = true;
        composerStatus.textContent = error.message || "حدث خطأ أثناء معالجة الطلب.";
    } finally {
        resultLoading.hidden = true;
        composerForm.classList.remove("is-loading");
        composerForm.removeAttribute("aria-busy");
        submitButton.disabled = false;
        promptInput.disabled = false;
        serviceCards.forEach((card) => {
            card.disabled = false;
        });
    }
});

sidebar.querySelectorAll("[data-panel]").forEach((item) => {
    item.addEventListener("click", () => {
        setSidebarOpen(false);
        if (item.dataset.panel === "history") {
            try {
                showHistory();
            } catch (error) {
                composerStatus.textContent = error.message || "تعذر قراءة سجل البحث.";
            }
        } else if (item.dataset.panel === "about") {
            aboutModal.showModal();
        }
    });
});

document.querySelectorAll("[data-close-modal]").forEach((button) => {
    button.addEventListener("click", () => {
        button.closest("dialog").close();
    });
});

document.querySelectorAll(".app-modal").forEach((modal) => {
    modal.addEventListener("close", () => {
        if (document.body.classList.contains("sidebar-open")) {
            setSidebarOpen(false);
        }
    });
});

window.digitalAI = {
    get selectedService() {
        return selectedService;
    }
};
