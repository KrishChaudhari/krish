package base;

import org.openqa.selenium.WebDriver;
import config.ConfigReader;
import factory.DriverFactory;
import utils.ScreenshotUtil;
import utils.ExtentManager;
import com.aventstack.extentreports.ExtentReports;
import com.aventstack.extentreports.ExtentTest;

public class BaseTest {
    protected WebDriver driver;
    protected ExtentReports report;
    protected ExtentTest test;

    public void setUp(String testName) {
        
        report = ExtentManager.getReport();
        test = report.createTest(testName);

        String browser = ConfigReader.getProperty("browser");
        driver = DriverFactory.initDriver(browser);
        driver.get(ConfigReader.getProperty("baseUrl"));
    }

    public void tearDown() {
        if (driver != null) {
            driver.quit();
        }
        if (report != null) {
            report.flush();
        }
    }

    public void captureFailure(String testName) {
        String path = ScreenshotUtil.captureScreenshot(driver, testName);
        test.fail("Test Failed, Screenshot saved at: " + path);
        
        System.out.println("Test Failed, Screenshot saved at: " + path);
        System.out.flush();
        
    }
}
