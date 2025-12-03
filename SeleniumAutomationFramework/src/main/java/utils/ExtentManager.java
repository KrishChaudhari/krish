package utils;

import com.aventstack.extentreports.ExtentReports;
import com.aventstack.extentreports.reporter.ExtentSparkReporter;
import config.ConfigReader;

public class ExtentManager {
    private static ExtentReports extent;

    public static ExtentReports getReport() {
        if (extent == null) {
            String reportPath = ConfigReader.getProperty("reportPath");
            ExtentSparkReporter reporter = new ExtentSparkReporter(reportPath);
            extent = new ExtentReports();
            extent.attachReporter(reporter);
        }
        return extent;
    }
}
