package utils;

import com.aventstack.extentreports.ExtentReports;
import com.aventstack.extentreports.reporter.ExtentSparkReporter;
import config.ConfigReader;
import org.apache.log4j.Logger;

public class ExtentManager {
    private static final Logger log = Logger.getLogger(ExtentManager.class);
    private static ExtentReports extent;

    // Return ExtentReports instance (initialize if null)
    public static ExtentReports getReport() {
        if (extent == null) {
            String reportPath = ConfigReader.getProperty("reportPath");
            ExtentSparkReporter reporter = new ExtentSparkReporter(reportPath);
            extent = new ExtentReports();
            extent.attachReporter(reporter);
            log.info("Extent report initialized at: " + reportPath);
        }
        return extent;
    }
}
