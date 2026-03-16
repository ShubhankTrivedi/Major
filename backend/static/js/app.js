const resultDiv = document.getElementById("result");
const chatWindow = document.getElementById("chatWindow");

function addChat(text, type = "bot") {
  const bubble = document.createElement("div");
  bubble.className = `chat-bubble ${type === "user" ? "chat-user" : "chat-bot"}`;
  bubble.textContent = text;
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function renderGuideList(title, items) {
  if (!items || !items.length) return "";
  return `<p><strong>${title}</strong></p><ul>${items.map((item) => `<li>${item}</li>`).join("")}</ul>`;
}

document.getElementById("analyzeBtn").addEventListener("click", async () => {
  const fileInput = document.getElementById("imageInput");
  const scanType = document.getElementById("scanType").value;

  if (!fileInput.files.length) {
    alert("Please upload an image first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  resultDiv.classList.remove("hidden");
  resultDiv.innerHTML = "Analyzing image...";

  try {
    const endpoint = scanType === "eye" ? "/api/predict/eye" : "/api/predict";
    const response = await fetch(endpoint, {
      method: "POST",
      body: formData,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    const prediction = data.prediction;
    const guide = data.guide;
    const gradcamOverlay = data.gradcam_overlay || "";

    const riskClass = `risk-${prediction.risk_level.toLowerCase()}`;
    resultDiv.innerHTML = `
      <h3>${scanType === "eye" ? "Eye" : "Skin"} Prediction: ${prediction.predicted_disease}</h3>
      <p><strong>Confidence:</strong> ${prediction.confidence}%</p>
      <p><strong>Risk Level:</strong> <span class="${riskClass}">${prediction.risk_level}</span></p>
      <p><strong>Overview:</strong> ${guide.overview}</p>
      ${
        gradcamOverlay
          ? `<p><strong>Detected Region Highlight (Grad-CAM):</strong></p><img src="${gradcamOverlay}" alt="Grad-CAM overlay" style="max-width: 100%; border-radius: 10px; border: 1px solid #dbe2ea;" />`
          : ""
      }
      ${renderGuideList("Immediate steps", guide.immediate_steps)}
      ${renderGuideList("Home care", guide.home_care)}
      ${renderGuideList("When to see a doctor", guide.when_to_see_doctor)}
      <p><em>${data.disclaimer}</em></p>
    `;

    addChat(
      `Your ${scanType} scan result is ${prediction.predicted_disease}. Ask me what to do next, home care, warning signs, or doctor advice.`,
      "bot"
    );
  } catch (err) {
    resultDiv.innerHTML = `Error: ${err.message}`;
  }
});

document.getElementById("sendBtn").addEventListener("click", async () => {
  const chatInput = document.getElementById("chatInput");
  const message = chatInput.value.trim();

  if (!message) return;

  addChat(message, "user");
  chatInput.value = "";

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Chat failed.");
    }

    addChat(data.reply, "bot");
  } catch (err) {
    addChat(`Error: ${err.message}`, "bot");
  }
});

document.getElementById("doctorBtn").addEventListener("click", async () => {
  const city = document.getElementById("city").value.trim();
  const state = document.getElementById("state").value.trim();
  const doctorList = document.getElementById("doctorList");

  if (!city) {
    alert("Enter at least a city.");
    return;
  }

  doctorList.innerHTML = "<li>Searching...</li>";

  try {
    const query = new URLSearchParams({ city, state, radius_km: "10" });
    const response = await fetch(`/api/doctors?${query.toString()}`);
    const data = await response.json();

    if (!response.ok) {
      throw new Error("Could not fetch doctors.");
    }

    if (!data.doctors.length) {
      doctorList.innerHTML = "<li>No nearby doctors found. Try a nearby larger city.</li>";
      return;
    }

    doctorList.innerHTML = data.doctors
      .map(
        (doctor) =>
          `<li><strong>${doctor.name}</strong> (${doctor.distance_km} km) ${doctor.address ? `- ${doctor.address}` : ""}</li>`
      )
      .join("");
  } catch (err) {
    doctorList.innerHTML = `<li>Error: ${err.message}</li>`;
  }
});

addChat("Upload an image to start. I can then guide next steps based on your scan result.", "bot");
