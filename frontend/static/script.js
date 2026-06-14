const form = document.getElementById("predict-form");
const commentInput = document.getElementById("comment");
const clearButton = document.getElementById("clear-btn");
const resultBox = document.getElementById("result");
const modelName = document.getElementById("model-name");
const sentimentBadge = document.getElementById("sentiment-badge");
const cleanComment = document.getElementById("clean-comment");
const message = document.getElementById("message");
const modelButtons = document.querySelectorAll("[data-model]");

const labels = {
    positive: "Tích cực",
    neutral: "Trung lập",
    negative: "Tiêu cực",
};

modelButtons.forEach((button) => {
    button.addEventListener("click", async () => {
        await predictByModel(button.dataset.model);
    });
});

clearButton.addEventListener("click", () => {
    commentInput.value = "";
    resultBox.classList.add("hidden");
    showMessage("");
    commentInput.focus();
});

async function predictByModel(modelKey) {
    const comment = commentInput.value.trim();
    if (!comment) {
        showMessage("Vui lòng nhập comment.");
        return;
    }

    setLoading(true);
    showMessage("");

    try {
        const response = await fetch(`/api/predict/${modelKey}`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ comment }),
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Không thể dự đoán comment này.");
        }

        showPredictResult(data.model_name, data.sentiment, data.clean_comment);
    } catch (error) {
        resultBox.classList.add("hidden");
        showMessage(error.message);
    } finally {
        setLoading(false);
    }
}

function showPredictResult(selectedModelName, sentiment, cleanedText) {
    modelName.textContent = selectedModelName;
    sentimentBadge.className = `badge ${sentiment}`;
    sentimentBadge.textContent = `${labels[sentiment] || sentiment} (${sentiment})`;
    cleanComment.textContent = `Comment sau tiền xử lý: ${cleanedText}`;
    resultBox.classList.remove("hidden");
}

function showMessage(text) {
    message.textContent = text;
}

function setLoading(isLoading) {
    modelButtons.forEach((button) => {
        button.disabled = isLoading;
    });
}
