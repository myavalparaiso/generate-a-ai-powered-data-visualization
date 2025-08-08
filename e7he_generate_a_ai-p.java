import java.util.ArrayList;
import java.util.List;

import org.jfree.chart.ChartFactory;
import org.jfree.chart.ChartFrame;
import org.jfree.chart.JFreeChart;
import org.jfree.chart.plot.PlotOrientation;
import org.jfree.data.category.DefaultCategoryDataset;

import weka.classifiers.Evaluation;
import weka.classifiers.trees.J48;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

public class e7he_generate_a_ai_p {
    public static void main(String[] args) throws Exception {
        // Load dataset
        Instances dataset = DataSource.read("data.arff");
        dataset.setClassIndex(dataset.numAttributes() - 1);

        // Train AI model
        J48 j48 = new J48();
        j48.buildClassifier(dataset);
        Evaluation evaluation = new Evaluation(dataset);
        evaluation.evaluateModel(j48, dataset);

        // Generate data for visualization
        List<String> categories = new ArrayList<>();
        List<Double> values = new ArrayList<>();
        for (int i = 0; i < dataset.numInstances(); i++) {
            categories.add(dataset.instance(i).stringValue(0));
            values.add(evaluation.precision(dataset.instance(i)));
        }

        // Create dataset for visualization
        DefaultCategoryDataset datasetVis = new DefaultCategoryDataset();
        for (int i = 0; i < categories.size(); i++) {
            datasetVis.addValue(values.get(i), "Precision", categories.get(i));
        }

        // Create chart
        JFreeChart chart = ChartFactory.createLineChart(
            "AI-Powered Data Visualization",
            "Category",
            "Precision",
            datasetVis,
            PlotOrientation.VERTICAL,
            false,
            true,
            false
        );

        // Display chart
        ChartFrame frame = new ChartFrame("AI-Powered Data Visualization", chart);
        frame.pack();
        frame.setVisible(true);
    }
}