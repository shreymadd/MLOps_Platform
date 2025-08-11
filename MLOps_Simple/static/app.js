const { createApp } = Vue;

createApp({
  data() {
    return {
      features: [
        { id: "sepal_length", label: "Sepal length", value: null },
        { id: "sepal_width", label: "Sepal width", value: null },
        { id: "petal_length", label: "Petal length", value: null },
        { id: "petal_width", label: "Petal width", value: null },
      ],
      resultLabel: "",
      probabilities: [],
      loading: false,
      error: "",
      classNames: ["setosa", "versicolor", "virginica"],
      runs: [],
      selectedRuns: [],
      accuracyDiff: null,
    };
  },
  mounted() {
    this.fetchRuns();
  },
  computed: {
    canPredict() {
      return this.features.every((f) => typeof f.value === "number" && !isNaN(f.value));
    },
  },
  methods: {
    async fetchRuns() {
      try {
        const res = await fetch("/models");
        if (res.ok) {
          this.runs = await res.json();
        }
      } catch {}
    },
    async predict() {
      if (!this.canPredict) return;
      this.error = "";
      this.resultLabel = "";
      this.probabilities = [];
      this.loading = true;

      const instance = this.features.map((f) => parseFloat(f.value));
      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ instances: [instance] }),
        });
        const data = await response.json();
        if (response.ok) {
          this.resultLabel = data.labels[0];
          this.probabilities = data.probabilities[0];
        } else {
          this.error = data.detail || "Unknown error";
        }
      } catch (err) {
        this.error = err.message;
      } finally {
        this.loading = false;
      }
    },
    compareSelected() {
      if (this.selectedRuns.length !== 2) return;
      const [run1, run2] = this.selectedRuns;
      fetch(`/compare?run1=${run1}&run2=${run2}`)
        .then((r) => r.json())
        .then((data) => {
          this.accuracyDiff = data.accuracy_diff;
        });
    },
    randomSample() {
      // Typical Iris ranges
      const ranges = [
        [4.3, 7.9], // sepal length
        [2.0, 4.4], // sepal width
        [1.0, 6.9], // petal length
        [0.1, 2.5], // petal width
      ];
      this.features.forEach((f, idx) => {
        const [min, max] = ranges[idx];
        f.value = +(Math.random() * (max - min) + min).toFixed(1);
      });
      this.resultLabel = "";
      this.probabilities = [];
      this.error = "";
    },
    resetForm() {
      this.features.forEach((f) => (f.value = null));
      this.resultLabel = "";
      this.probabilities = [];
      this.error = "";
    },
  },
}).mount("#app"); 